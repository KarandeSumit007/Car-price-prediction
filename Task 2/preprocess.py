import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.preprocessing import OrdinalEncoder


df=pd.read_csv(r"C:\Users\Sumit Karande\1Internpe\Task 2\car_basic_cleaned.csv")

#0 current shape is 
print("current shape : ",df.shape)

# 1 there were 7 duplicates formed during EDA
print("duplicates before : ",df.duplicated().sum())
df.drop_duplicates(inplace=True)
print("duplicates after ",df.duplicated().sum()) #verified


# 2 checking misiing for strategies
print("="*100)
#missing count after Nan filled propperly in eda
print(df.isna().sum())

print("="*100)

# 2 handling missing:
# a target can't be imputed — drop only these rows, nothing else
df = df.dropna(subset=["Price"])

# b split BEFORE any statistical imputation (median/mode), to avoid leakage
X = df.drop(columns=["Price"])
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# c numeric columns — median (robust to the skew/outliers you found earlier)
num_imputer = SimpleImputer(strategy='median')
X_train[['year', 'kms_driven']] = num_imputer.fit_transform(X_train[['year', 'kms_driven']])
X_test[['year', 'kms_driven']]  = num_imputer.transform(X_test[['year', 'kms_driven']])  # no fit here

# d fuel_type — binary, so most frequent value
fuel_imputer = SimpleImputer(strategy='most_frequent')
X_train[['fuel_type']] = fuel_imputer.fit_transform(X_train[['fuel_type']])
X_test[['fuel_type']]  = fuel_imputer.transform(X_test[['fuel_type']])

# e name/company — constant string fill, no leak risk since nothing is "learned"
#    safe to do on train and test independently, same fixed value either way
X_train[['name', 'company']] = X_train[['name', 'company']].fillna("Unknown")
X_test[['name', 'company']]  = X_test[['name', 'company']].fillna("Unknown")

# sanity check — should all be 0 now
print("for features of training : \n",X_train.isna().sum())
print("for features of test : \n",X_test.isna().sum())
print("duplicates of price column : ",df['Price'].isna().sum())
print("="*100)

# 3 handling outliers without leaking so test kept as it is so machine we make it rare case condition
# 3a)  combine train features + target temporarily — Price lives in y_train, year/kms_driven live in X_train,
# so you need them together to inspect and drop matching rows correctly
train_combined = X_train.copy()
train_combined["Price"] = y_train

# 3b) inspect actual suspect rows before deciding anything — don't guess a threshold blind
print("highest 3 of price : \n",train_combined.nlargest(3, "Price"))       # 85 lakh outlier is not in train(must be in test let it be let model learn)
print("smallest 3 of year : \n",train_combined.nsmallest(3, "year"))        # ~1995 2 ouliers are in train handle them 
print("highest 3 of drive : \n",train_combined.nlargest(3, "kms_driven"))   # ~4L kms single outlier is in train hanle them
print("="*100)
# 3c) apply limit cap to drive only as per preprocess report
# Capping  training set only
X_train["kms_driven"] = X_train["kms_driven"].clip(upper=280000)
print("highest 3 of drive after limit cap : \n",X_train.nlargest(3, "kms_driven"))
print("="*100)

# 3d) the 85 lakh outlier turned out to be sitting in test, not train (per 3b above) —
# but the fix isn't to leave it there. its a single one-of-a-kind value with zero

test_combined = X_test.copy()
test_combined["Price"] = y_test
print("highest 3 of price in test : \n", test_combined.nlargest(3, "Price"))
print("="*100)

PRICE_OUTLIER_CUTOFF = 6000000  # anything at/above this is the rare luxury outlier, drop it

train_outlier_idx = train_combined[train_combined["Price"] >= PRICE_OUTLIER_CUTOFF].index
test_outlier_idx  = test_combined[test_combined["Price"] >= PRICE_OUTLIER_CUTOFF].index

X_train = X_train.drop(index=train_outlier_idx)
y_train = y_train.drop(index=train_outlier_idx)
X_test  = X_test.drop(index=test_outlier_idx)
y_test  = y_test.drop(index=test_outlier_idx)

print(f"dropped {len(train_outlier_idx)} price outlier(s) from train, {len(test_outlier_idx)} from test")
print("="*100)

#additional:
#while encoding found that there is swift in company name intsead of maruti such single row exist though handling it
print((X_train["company"] == "Swift").sum()) #found in train split
X_train["company"] = X_train["company"].replace("Swift", "Maruti")
#now 26 unique count
print("="*100)


# 4 encoding : 
# 4_0a)converting fuel encoding to one hot
#6 for fuel type — one hot encoding since petrol/diesel/lpg have no real order
# fuel_type was already label-encoded to 0/1/2 in eda.py (petrol/diesel/lpg), so it's
# numeric here, not string — .str cleaning isn't applicable, just map codes back to
# labels for readable dummy names. Done on X_train/X_test (post-imputation), not df,
# so the dummies actually survive into train_df/test_df below instead of being discarded
print("unique count of fuel ", X_train["fuel_type"].nunique())
print(pd.unique(X_train["fuel_type"]))

fuel_labels = {0: "petrol", 1: "diesel", 2: "lpg"}
fuel_categories = ["diesel", "lpg", "petrol"]  # alphabetical — matches get_dummies' default column ordering

# pd.Categorical with a fixed categories list forces get_dummies to emit all 3 fuel
# columns even if a category has zero rows in this particular split — needed so the
# Streamlit app's LPG option always has a real column to set, not just petrol/diesel
X_train["fuel_type"] = pd.Categorical(X_train["fuel_type"].map(fuel_labels), categories=fuel_categories)
X_test["fuel_type"]  = pd.Categorical(X_test["fuel_type"].map(fuel_labels), categories=fuel_categories)

X_train = pd.get_dummies(X_train, columns=["fuel_type"], prefix="fuel")
X_test  = pd.get_dummies(X_test, columns=["fuel_type"], prefix="fuel")

# align test's dummy columns to train's — pure safety net now, not load-bearing,
# since both splits already carry all 3 fuel columns via the fixed categories above
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 4a) company

# ordinal encoding swapped for target (mean price) encoding — company has no real
# order, so an arbitrary index (Tata=10 < Toyota=14) means nothing to the model.
# fit/computed on TRAIN ONLY to avoid leakage, smoothed so low-count companies
# don't just memorize their one or two prices
global_mean_price = y_train.mean()
SMOOTHING = 10  # higher = trust global mean more when a company has few rows

company_stats = X_train.assign(Price=y_train).groupby("company")["Price"].agg(["mean", "count"])
company_stats["smoothed_mean"] = (
    company_stats["mean"] * company_stats["count"] + global_mean_price * SMOOTHING
) / (company_stats["count"] + SMOOTHING)
company_encoder = company_stats["smoothed_mean"].to_dict()  # keeping the name "company_encoder" so rest of script doesn't need renaming

X_train["company"] = X_train["company"].map(company_encoder)
X_test["company"] = X_test["company"].map(company_encoder).fillna(global_mean_price)  # unseen company -> global mean instead of -1

#checking labels
print("categeories found : \n",company_stats)
print("company encoding sample : ",X_train["company"].head().tolist()) #looking 5 of train split that shows codes instead of company name
print("="*100)

# 4b) frequency encoding for name column ....Learn frequencies from TRAIN ONLY (avoids leakage)
# switched to mean (target) encoding — frequency only captured how often a name
# appears, not what it sells for. name is more granular than company, so this should
# carry more price signal. Same smoothed approach as 4a, reusing global_mean_price
#
# turned out plain mean encoding leaks: most names appear only 1-3 times in train,
# so the "smoothed" mean for a name is still built largely from the row's OWN price —
# the model can nearly look up the answer, which is why name importance jumped to 0.68
# but RMSE got worse (overfit on common names, blew up on names seen once).
# fix: out-of-fold (K-fold) encoding for TRAIN — each row's name-mean is computed using
# only the OTHER folds, so a row's own price never feeds its own encoded value.
NAME_SMOOTHING = 10  # same logic as company's SMOOTHING — distrust rare names' raw mean

# final encoder, fit on the FULL X_train — this is what maps X_test (test rows were
# never used to fit it, so no leakage risk there, same as company in 4a)
name_stats = X_train.assign(Price=y_train).groupby("name")["Price"].agg(["mean", "count"])
name_stats["smoothed_mean"] = (
    name_stats["mean"] * name_stats["count"] + global_mean_price * NAME_SMOOTHING
) / (name_stats["count"] + NAME_SMOOTHING)
name_encoder = name_stats["smoothed_mean"].to_dict()

# out-of-fold encoding for X_train itself — 5 folds, each row gets its name-mean
# computed from the other 4 folds only
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_name_encoded = pd.Series(index=X_train.index, dtype=float)

for fold_fit_idx, fold_apply_idx in kf.split(X_train):
    fold_X = X_train.iloc[fold_fit_idx]
    fold_y = y_train.iloc[fold_fit_idx]
    fold_stats = fold_X.assign(Price=fold_y).groupby("name")["Price"].agg(["mean", "count"])
    fold_stats["smoothed_mean"] = (
        fold_stats["mean"] * fold_stats["count"] + global_mean_price * NAME_SMOOTHING
    ) / (fold_stats["count"] + NAME_SMOOTHING)
    fold_encoder = fold_stats["smoothed_mean"].to_dict()

    apply_names = X_train["name"].iloc[fold_apply_idx]
    # name unseen within this fold's other 4 folds -> global mean instead of NaN
    oof_name_encoded.iloc[fold_apply_idx] = apply_names.map(fold_encoder).fillna(global_mean_price)

 # Apply to train — out-of-fold version, not the leaky direct map
X_train["name"] = oof_name_encoded

 # Apply same mapping to test, unseen names in test -> global mean instead of 0
X_test["name"] = X_test["name"].map(name_encoder).fillna(global_mean_price)

 #verifying
print("encoding in train : ",X_train["name"].head().tolist())
print("same mapped to test to avoid data leak : ",X_test["name"].head().tolist())
print("="*100)

#can we combine x_train and y train thwn add new column of split value 0/1 
# then x_test,y_test with new column split value(0/1) so in train.py we will split with flag 1 as training and 0 as test split
train_df = X_train.copy()
train_df["Price"] = y_train
train_df["split"] = 1   # train

test_df = X_test.copy()
test_df["Price"] = y_test
test_df["split"] = 0    # test

processed_df = pd.concat([train_df, test_df], ignore_index=True)

processed_df.to_csv(r"C:\Users\Sumit Karande\1Internpe\Task 2\processed_data.csv", index=False)
print("file saved ...")

# 5 saving inference-time artifacts for the Streamlit app — same idea as the diabetes
# app's scaler.pkl: the app needs these to encode raw user input (typed name, selected
# company/fuel) the exact same way this script encoded training data, without
# re-deriving company_encoder/name_encoder from scratch inside the app
import pickle

inference_artifacts = {
    "company_encoder": company_encoder,        # company name -> smoothed mean price
    "name_encoder": name_encoder,              # car name -> smoothed mean price (full-train fit, same one used for X_test)
    "global_mean_price": global_mean_price,    # fallback for unseen company/name at inference time
    "feature_columns": list(X_train.columns),  # exact column order the model expects
    "known_companies": sorted(company_encoder.keys()),  # dropdown options for the app
}

artifacts_path = r"C:/Users/Sumit Karande/1Internpe/Task 2/inference_artifacts.pkl"
with open(artifacts_path, "wb") as f:
    pickle.dump(inference_artifacts, f)

print("inference artifacts saved ...")