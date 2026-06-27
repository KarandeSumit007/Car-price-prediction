import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
warnings.filterwarnings('ignore')

df=pd.read_csv(r"C:\Users\Sumit Karande\1Internpe\Task 2\quikr_car.csv")
print("="*100) #basic eda
print(df.shape)
print("head of dataset :\n",df.head) #showed weird entries instead of nan at place of missing
print(df.dtypes) #showed that all are str type

print("duplicated rows: ",df.duplicated().sum()) #93 duplicated rows

print("="*100)
#missing count is ofiicial nan filled for missing
print("missings of col1 name:",df["name"].isna().sum())
print("missings of col2 company:",df["company"].isna().sum())
print("missings of col3 year:",df["year"].isna().sum())
print("missings of col4 price:",df["Price"].isna().sum())
print("missings of col5 kms_driven:",df["kms_driven"].isna().sum())
print("missings of col6 fuel type:",df["fuel_type"].isna().sum())

print("="*100)

print("\n\nunique count of car names",df["name"].nunique()) #525
print("unique count of company names",df["company"].nunique()) #48

print("="*100)
#to plot histogram/box we need to """some pre process""" it here

#0 droping duplicates: 
df.drop_duplicates(inplace=True) #inplace true avoid another dataframe and modifies og df

#1 for name taking first 3 strings only
df["name"] = df["name"].str.lower().str.split().str[:3].str.join(' ')

#2 for company convert to titile(), Tara->Tata, remove weird entries
df['company'] = df['company'].str.strip().str.title() # so strips and every name will have first letter capital
print("unique count of company names",df["company"].nunique())
print(df['company'].value_counts());

 #that showed Tara and weirds so handling them as :
df["company"]=df["company"].replace('Tara', 'Tata', regex=False) #1 unique count of tara so replace
 #here replace is used not str.replace since str.replace checks for substrings not whole cell to be 'Tara' so replace is used 

 #weird values barely has 2 cardinality so applying loop :
for weird in ["Used","Sale","Urgent","Land","Selling","Urjent","Very","I","2012","Well","All","7","9","Scratch","Sell","Any"]:
    df["company"]=df["company"].replace(weird, np.nan, regex=False)

#3 for year: it seen it has numbers without comas etc so safe to typecast also its missing has weird str so it will be handled
df["year"]=pd.to_numeric(df["year"],errors="coerce") #so other than numerical string other will be converted as nan

#4 for price: it has comas in str like "4,15,000" so clean->typecast
df["Price"]=df["Price"].str.replace(',','',regex=False) 
#regex used to avoid meaning of symbol as something else 
#(like "." means remove all, so regex make sure we treat it with literal character)
df["Price"]=pd.to_numeric(df["Price"],errors="coerce") #so all becomes numeric and str like "ask for price"-> NAN

#5 for drive : it has official nan so the thing is removing unt kms and comas in numerical string
df["kms_driven"] = (df["kms_driven"]
                    .str.lower()                              #for safety
                    .str.replace(',', '', regex=False)        # remove commas
                    .str.replace('kms', '', regex=False)      # remove "kms"
                    .str.strip())                             # remove leftover spaces
df["kms_driven"]=pd.to_numeric(df["kms_driven"],errors="coerce")

#6 for fuel type lets use codes petrol=1,disel=0
print("unique count of fuel ",df["fuel_type"].nunique())
print(pd.unique(df["fuel_type"]))
df['fuel_type'] = df['fuel_type'].str.lower().str.strip().map({"petrol": 0, "diesel": 1,"lpg":2}) #label encoding

print("="*100)

#verifying d types and missing filled with nan
print(df.isna().sum())
print(df.dtypes)

print("="*100)
#

#now working on names and companies
print("\n\nunique count of car names",df["name"].nunique()) #525 -> 296
print("unique count of company names",df["company"].nunique()) #48 -> 27

#for name to be valid first word must be of cleaned company
first_word = df["name"].str.split().str[0]
mismatch = first_word != df["company"].str.lower()
print("name that doesnt starts with its company name \n",df[mismatch][["name", "company"]])


# 1) recover company where it's NaN but a known brand is hiding inside `name`
known_companies = df["company"].dropna().unique().tolist()
pattern = '|'.join([re.escape(c.lower()) for c in known_companies])

extracted = df["name"].str.extract(f'({pattern})', flags=re.IGNORECASE)[0]
df["company"] = df["company"].fillna(extracted.str.title())

# 2) special case: "Land" was in the weird-list and got nuked, but "land rover freelander"
#    is a real brand the regex above can't catch (Land Rover isn't in known_companies)
df.loc[df["name"].str.contains("land rover", case=False, na=False), "company"] = "Land Rover"

# 3) names that are pure junk (no usable car info, even after company is recovered above)
junk_names = [
    "i want to", "selling car ta", "urje", "used bt new", "very good condition",
    "i want sale", "all paper updated", "urgent sell my", "sell my car",
    "urgent sale ta", "any type car", "sale tata", "sale hyundai xcent",
    "used commercial maruti", "2012 tata sumo", "well mentained tata",
    "7 seater mahindra", "9 seater mahindra", "scratch less tata"
]
df.loc[df["name"].isin(junk_names), "name"] = np.nan

# 4) typo group (yama/hyun/ta) — left untouched on purpose, company already correct there

print("="*100)
#verifying name cardinality after junk removed
print("\n\nunique count of car names after junk removed : ",df["name"].nunique()) #296->227



#now ploting histogram for truely numeric : year,price,drive
#then histogram of categeorical data : fueltype(0/1/nan) and company(27 strings) and name(277 strings)
#there no outliers in categeorical columns(fuel,company) so ploting box plot of year,price,drive only
sns.set_theme(style="whitegrid", palette="muted")

# 6 histogram plots : year, price, kms_driven, fuel, company, name ----------
fig1, axes1 = plt.subplots(2, 3, figsize=(18, 10))

sns.histplot(df["year"], bins=30, ax=axes1[0,0], kde=True, color="steelblue")
axes1[0,0].set_title("Year Distribution")
axes1[0,0].set_xlabel("Year")
axes1[0,0].set_ylabel("Frequency")

sns.histplot(df["Price"], bins=30, ax=axes1[0,1], kde=True, color="darkorange")
axes1[0,1].set_title("Price Distribution")
axes1[0,1].set_xlabel("Price (Rs)")
axes1[0,1].set_ylabel("Frequency")

sns.histplot(df["kms_driven"], bins=30, ax=axes1[0,2], kde=True, color="seagreen")
axes1[0,2].set_title("Kms Driven Distribution")
axes1[0,2].set_xlabel("Kms Driven")
axes1[0,2].set_ylabel("Frequency")

fuel_counts = df["fuel_type"].value_counts(dropna=False)
sns.barplot(x=fuel_counts.index.astype(str), y=fuel_counts.values, ax=axes1[1,0])
axes1[1,0].set_title("Fuel Type Count")
axes1[1,0].set_xlabel("Fuel Type (1=Petrol, 0=Diesel)")
axes1[1,0].set_ylabel("Count")

company_counts = df["company"].value_counts()
sns.barplot(x=company_counts.index, y=company_counts.values, ax=axes1[1,1])
axes1[1,1].set_title("Company Count")
axes1[1,1].set_xlabel("Company")
axes1[1,1].set_ylabel("Count")
axes1[1,1].tick_params(axis='x', rotation=90)

name_counts = df["name"].value_counts().head(20)
sns.barplot(x=name_counts.index, y=name_counts.values, ax=axes1[1,2])
axes1[1,2].set_title("Top 20 Car Names")
axes1[1,2].set_xlabel("Name")
axes1[1,2].set_ylabel("Count")
axes1[1,2].tick_params(axis='x', rotation=90)

plt.tight_layout()
plt.show()   # script pauses here until this window is closed

# 3 box plots: year, price, kms_driven ----------
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))

sns.boxplot(y=df["year"], ax=axes2[0], color="steelblue")
axes2[0].set_title("Year Boxplot")
axes2[0].set_ylabel("Year")

sns.boxplot(y=df["Price"], ax=axes2[1], color="darkorange")
axes2[1].set_title("Price Boxplot")
axes2[1].set_ylabel("Price (Rs)")

sns.boxplot(y=df["kms_driven"], ax=axes2[2], color="seagreen")
axes2[2].set_title("Kms Driven Boxplot")
axes2[2].set_ylabel("Kms Driven")

plt.tight_layout()
plt.show()

print("duplicated rows: ",df.duplicated().sum()) #after cleaning wierds,junk we got new duplicates 7 (i will handle in later pre process)

df.to_csv(r"C:\Users\Sumit Karande\1Internpe\Task 2\car_basic_cleaned.csv",index=False)
print("file saved ...")