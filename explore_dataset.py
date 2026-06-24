import pandas as pd

excel_file = pd.ExcelFile("CWRU Bearing Fault Feature Matrix (1).xlsx")

print("Sheet Names:")
print(excel_file.sheet_names)

for sheet in excel_file.sheet_names:
    print("\n" + "="*50)
    print("Sheet:", sheet)

    df = pd.read_excel(
        "CWRU Bearing Fault Feature Matrix (1).xlsx",
        sheet_name=sheet
    )

    print("Shape:", df.shape)
    print(df.head())