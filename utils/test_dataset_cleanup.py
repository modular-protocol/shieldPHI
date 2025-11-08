import re
import pandas as pd

def clean_dictionary(input_csv_path, output_csv_path, column_name):
    df = pd.read_csv(input_csv_path)

    # Filter rows with non-string or nulls in column
    df = df[df[column_name].apply(lambda x: isinstance(x, str))]

    # Strip whitespace, remove short entries, and entries with unwanted chars
    def is_valid_name(name):
        if len(name.strip()) < 3:
            return False
        # Only letters, spaces, hyphen, apostrophe allowed
        if re.search(r"[^a-zA-Z\s\'\-]", name):
            return False
        return True

    df[column_name] = df[column_name].str.strip()
    df = df[df[column_name].apply(is_valid_name)]

    # Drop duplicates
    df = df.drop_duplicates(subset=[column_name])

    print(f"Cleaned dictionary size for {column_name}: {len(df)}")
    df.to_csv(output_csv_path, index=False)

    print(df.head(5))


if __name__ == "__main__":
    # Example cleaning
    clean_dictionary("../data/dictionaries/forenames.csv", "../data/dictionaries/forenames_clean.csv", "forename")
    clean_dictionary("../data/dictionaries/surnames.csv", "../data/dictionaries/surnames_clean.csv", "surname")

