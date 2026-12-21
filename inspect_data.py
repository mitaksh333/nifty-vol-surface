import glob
import pandas as pd

files = glob.glob("data/BhavCopy_NSE_FO*.csv")
if not files:
    raise SystemExit("No BhavCopy file found inside the data folder.")

df = pd.read_csv(files[0])
print("File:   ", files[0])
print("Rows:   ", len(df))
print("Columns:", ", ".join(df.columns))

if "TckrSymb" in df.columns:
    nifty = df[df["TckrSymb"] == "NIFTY"]
    print("\nNIFTY rows:", len(nifty))
    for col in ["FinInstrmTp", "OptnTp", "XpryDt"]:
        if col in nifty.columns:
            print(f"{col} values:", sorted(nifty[col].dropna().astype(str).unique()))
    print("\nOne NIFTY row, every column:")
    print(nifty.iloc[0].to_string())