import sys, pandas as pd, numpy as np
d = pd.read_csv(sys.argv[1], low_memory=False)
for c in ["Arrival_time","Roomed_time","Dispo_time","Admit_time","Departure_time"]:
    d[c] = pd.to_datetime(d[c], errors="coerce", utc=True)
h = lambda a, b: (d[a]-d[b]).dt.total_seconds()/3600
d["los_h"] = h("Departure_time","Arrival_time")
d["adm_h"] = h("Admit_time","Arrival_time")
print("rows", len(d), "missing: ", {c: int(d[c].isna().sum()) for c in ["Roomed_time","Dispo_time","Admit_time","Departure_time"]})
el = d[d.los_h > 2.0]
print("still in ED at 2h:", len(el), round(len(el)/len(d),3))
print("ED_dispo among eligible:", el.ED_dispo.value_counts().to_dict())
icu = el[el.ED_dispo=="ICU"]
print("ICU dispo among eligible:", len(icu), "admit time rel arrival (h) q:", icu.adm_h.quantile([.05,.25,.5,.75,.95]).round(2).to_dict(), "depart q:", icu.los_h.quantile([.5,.9]).round(2).to_dict())
print("ICU dispo with Admit_time <= Arrival+26h:", int((icu.adm_h<=26).sum()), " Departure<=26h:", int((icu.los_h<=26).sum()))
print("ICU dispo, Admit_time <= 2h (event before landmark):", int((d[d.ED_dispo=='ICU'].adm_h<=2).sum()))
ex = el[el.DC_dispo=="Expired"]
print("Expired among eligible:", len(ex), " ED_dispo of expired:", ex.ED_dispo.value_counts().to_dict(), " Hosp_LOS(days) q:", ex.Hosp_LOS.describe().round(1).to_dict())
print("next-visit ICU (Dispo_class_next_visit==ICU) irrelevant to outcome")
print("Triage cols missing share:", d[["Triage_Temp","Triage_HR","Triage_RR","Triage_SpO2","Triage_SBP","Triage_DBP"]].isna().mean().round(3).to_dict())
print("age>=18:", int((d.Age>=18).sum()), "Age q:", d.Age.quantile([.05,.5,.95]).to_dict())
