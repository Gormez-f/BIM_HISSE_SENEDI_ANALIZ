import pandas as pd

def xlsx_to_csv(xlsx_file_path, csv_file_path):
    # Read the Excel file
    df = pd.read_excel(xlsx_file_path)
    
    # Write the DataFrame to a CSV file
    df.to_csv(csv_file_path, index=False)

# Example usage
xlsx_to_csv('data.xlsx', 'data.csv')