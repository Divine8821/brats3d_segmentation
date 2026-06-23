import pandas as pd

df = pd.read_csv(r"C:\Users\Divine\Desktop\Final_Project\brats3d_segmentation\analysis\leakage_v2_METRİCS\per_case_metrics.csv")
clean = df[df["group"] == "clean"]

subregions = ["Whole Tumor (WT)", "Tumor Core (TC)", "Enhancing Tumor (ET)", "NCR", "Edema"]

results = []
for sr in subregions:
    results.append({
        "Subregion": sr,
        "Mean Dice": clean[f"{sr}_dice"].mean(),
        "Std Dice": clean[f"{sr}_dice"].std(),
        "Mean HD95": clean[f"{sr}_hd95"].mean(),
        "Std HD95": clean[f"{sr}_hd95"].std(),
    })

print(pd.DataFrame(results).to_markdown(index=False))