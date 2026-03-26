# Methods related to data loading and all pre-processing steps will go here
import os
import re
import pandas as pd
import numpy as np
from Config import Config

# Try to import translation libraries, provide fallback if not available
try:
    from deep_translator import GoogleTranslator
    from langdetect import detect, LangDetectException
    TRANSLATION_AVAILABLE = True
except ImportError:
    TRANSLATION_AVAILABLE = False
    print("Warning: deep-translator or langdetect not installed. Translation will be skipped.")


def get_input_data() -> pd.DataFrame:
    """
    Load and concatenate all CSV files from the data directory.
    Add 'group' column to track which dataset each record came from.

    Returns:
    - DataFrame with all data loaded and 'group' column added
    """
    # Get the data directory path
    data_path = os.path.join(os.path.dirname(__file__), 'data')

    # Load both CSV files and add group identifier
    app_gallery = pd.read_csv(os.path.join(data_path, 'AppGallery.csv'))
    app_gallery['group'] = 'AppGallery'

    purchasing = pd.read_csv(os.path.join(data_path, 'Purchasing.csv'))
    purchasing['group'] = 'Purchasing'

    # Concatenate
    df = pd.concat([app_gallery, purchasing], ignore_index=True)

    # Keep original column names (Type 1, Type 2, Type 3, Type 4) plus group
    # Clean up any extra columns that might exist
    columns_to_keep = ['Ticket id', 'Interaction id', 'Interaction date', 'Mailbox',
                       Config.TICKET_SUMMARY, Config.INTERACTION_CONTENT,
                       'Innso TYPOLOGY_TICKET', 'Type 1', 'Type 2', 'Type 3', 'Type 4', 'group']
    existing_cols = [col for col in columns_to_keep if col in df.columns]
    df = df[existing_cols]

    print(f"Loaded {len(df)} records from {df['group'].nunique()} datasets: {df['group'].unique().tolist()}")
    return df


def de_duplication(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate emails based on Ticket Summary and Interaction content.
    Keep first occurrence to preserve original data integrity.

    Parameters:
    - df: Input DataFrame

    Returns:
    - De-duplicated DataFrame
    """
    # Remove duplicates based on text content columns
    df_dedup = df.drop_duplicates(
        subset=[Config.TICKET_SUMMARY, Config.INTERACTION_CONTENT],
        keep='first'
    ).reset_index(drop=True)

    print(f"De-duplication: {len(df)} -> {len(df_dedup)} records")
    return df_dedup


def noise_remover(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean text data by removing:
    - Email signatures
    - HTML tags and entities
    - URLs
    - Phone numbers (masked as *****(PHONE))
    - Repeated forwarded email chains
    - Special characters
    - Excessive whitespace

    Parameters:
    - df: Input DataFrame

    Returns:
    - DataFrame with cleaned text
    """
    def clean_text(text):
        if pd.isna(text) or text == '':
            return ''

        text = str(text)

        # Remove HTML entities (&amp;, &lt;, etc.)
        text = re.sub(r'&[a-zA-Z]+;', ' ', text)

        # Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)

        # Remove URLs
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'www\.\S+', '', text)

        # Remove email addresses
        text = re.sub(r'\S+@\S+\.\S+', '', text)

        # Remove phone patterns (including masked ones)
        text = re.sub(r'\*+\(PHONE\)', '', text)
        text = re.sub(r'\*+\(PER\)', '', text)
        text = re.sub(r'\*+\(LOC\)', '', text)
        text = re.sub(r'\+?\d{10,}', '', text)

        # Remove repeated signatures/boilerplate
        text = re.sub(r'Aspiegel SE.*?countries\.', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'From\s*:.*?Subject\s*:', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'Sent from my .*', '', text, flags=re.IGNORECASE)

        # Remove excessive punctuation
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)

        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text

    df = df.copy()
    df[Config.TICKET_SUMMARY] = df[Config.TICKET_SUMMARY].apply(clean_text)
    df[Config.INTERACTION_CONTENT] = df[Config.INTERACTION_CONTENT].apply(clean_text)

    # Remove rows with empty content after cleaning
    df = df[df[Config.INTERACTION_CONTENT].str.len() > 0]

    print(f"Noise removal complete. Records remaining: {len(df)}")
    return df.reset_index(drop=True)


def translate_to_en(texts: list) -> list:
    """
    Detect language and translate non-English text to English.
    Uses Google Translator API for translation.

    Parameters:
    - texts: List of text strings to translate

    Returns:
    - List of translated text strings
    """
    if not TRANSLATION_AVAILABLE:
        print("Translation skipped (libraries not available)")
        return texts

    translated_texts = []
    translator = GoogleTranslator(source='auto', target='en')
    translation_count = 0

    for i, text in enumerate(texts):
        if pd.isna(text) or text == '' or len(str(text).strip()) == 0:
            translated_texts.append('')
            continue

        text = str(text)

        try:
            # Detect language
            lang = detect(text)

            if lang != 'en':
                # Translate to English
                # Split long texts into chunks if necessary (API limit)
                if len(text) > 4500:
                    # Truncate very long texts
                    text = text[:4500]
                translated = translator.translate(text)
                translated_texts.append(translated if translated else text)
                translation_count += 1
            else:
                translated_texts.append(text)

        except Exception as e:
            # If detection/translation fails, keep original
            translated_texts.append(text)

    print(f"Translation complete. Translated {translation_count} non-English texts.")
    return translated_texts
