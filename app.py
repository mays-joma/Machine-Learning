"""Smart Telecom AI — decision support interface, preserving original training pipeline."""
import json
import html
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
ROOT=Path(__file__).parent
st.set_page_config(page_title='Smart Telecom AI',page_icon='✦',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.block-container{max-width:1450px;padding-top:4rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:linear-gradient(170deg,#f0e5f5,#f7eaf1 55%,#e1f0f6);border-right:1px solid #e0d5e8}
[data-testid="stSidebar"] [role="radiogroup"]{gap:7px}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:10px 12px;border-radius:10px;background:#ffffff85}
[data-testid="stMetric"]{background:#fff;border:1px solid #e6d9ed;border-radius:18px;padding:18px;box-shadow:0 5px 18px #a17ab314}
.hero{background:linear-gradient(115deg,#e5d4ef,#f7dce8 50%,#d8edf5);padding:30px;border-radius:24px;margin-bottom:12px;color:#302842}.hero h1{font-size:36px;margin:0;color:#302842}.hero p{margin:8px 0 0}.eyebrow{font-size:12px;letter-spacing:3px;font-weight:700;color:#725385}
[data-testid="stDataFrame"]{border-radius:12px} .stButton button,.stDownloadButton button{border-radius:12px} h2,h3{color:#514064}
[data-testid="stExpander"]{background:#fff;border-radius:14px}
</style>''',unsafe_allow_html=True)
@st.cache_resource
def load():
    return joblib.load(ROOT/'models/final_model.joblib'),json.loads((ROOT/'models/metadata.json').read_text())
try: model,meta=load()
except Exception as e:
    st.error(f'Model could not load: {e}. Use the original compatible environment or retrain with run_all.py.');st.stop()
@st.cache_data
def dataset():
    return pd.read_csv(ROOT/'data/Telco-Customer-Churn.csv')
D=dataset(); T=meta['test']; THR=meta['threshold']; F=meta['features']
def clean(df):
    x=df[F].copy()
    for c in meta['num_cols']: x[c]=pd.to_numeric(x[c],errors='coerce')
    x['SeniorCitizen']=x['SeniorCitizen'].replace({0:'No',1:'Yes','0':'No','1':'Yes'})
    return x

def scores(df): return model.predict_proba(clean(df))[:,1]
def warnings_for(df, historical=False):
    x=clean(df); notes=[]
    for c,(lo,hi) in meta['num_range'].items():
        n=int(((x[c]<lo)|(x[c]>hi)).sum())
        if n: notes.append(f'{c}: {n:,} values outside training range ({lo:g}–{hi:g}).')
    for c in meta['cat_cols']:
        n=int((x[c].notna() & ~x[c].isin(meta['cat_values'][c])).sum())
        if n: notes.append(f'{c}: {n:,} unknown categories; scores may be unreliable.')
    n=int(x.isna().any(axis=1).sum())
    if n: notes.append(f'{n:,} accounts have missing inputs; the trained pipeline imputes them.')
    if historical: notes.insert(0,'Historical sample includes training records. Scores are illustrative, not independent evaluation.')
    if notes:
        with st.expander(f'Data quality & limitations · {len(notes)} notices',expanded=False):
            for note in notes: st.write('• '+note)
    else: st.caption('Input checks: no missing, unknown or out-of-range values detected.')
def hero(title,sub): st.markdown(f'<div class="hero"><div class="eyebrow">SMART TELECOM / INTELLIGENCE STUDIO</div><h1>{title}</h1><p>{sub}</p></div>',unsafe_allow_html=True)
def metrics(items):
    for col,(k,v) in zip(st.columns(len(items)),items): col.metric(k,v)
def csv(name): return pd.read_csv(ROOT/'results'/name)
def recommend(r):
    a=[]
    if r['Contract']=='Month-to-month': a.append('Discuss a flexible longer-term contract.')
    if r['TechSupport']=='No' and r['InternetService']!='No': a.append('Offer a technical support consultation.')
    if r['MonthlyCharges']>70: a.append('Review plan affordability and usage.')
    return ' '.join(a) or 'Ask about service satisfaction and needs.'
with st.sidebar:
    st.markdown('## ✦ Smart Telecom\n**RETENTION STUDIO**')
    st.caption('CUSTOMER INTELLIGENCE / 01')
    pages=['Overview','Customer intelligence','Retention queue','Revenue simulator','Data explorer','Model laboratory','Experiment library','Model card']
    icons=['◈','◎','☷','◇','▤','◉','⚗','ⓘ']
    page=st.radio('Workspace',pages,format_func=lambda x: icons[pages.index(x)]+'  '+x,key='workspace')
    st.divider();st.caption('IBM Telco sample • Decision support, not automatic action');st.metric('Validation threshold',f'{THR:.0%}')
if page=='Overview':
    hero('Retention command center','Understand churn, prioritize outreach and explore the evidence.')
    metrics([('Dataset customers',f'{len(D):,}'),('Observed churn',f'{D.Churn.eq("Yes").mean():.1%}'),('Test ROC-AUC',f'{T["roc_auc"]:.1%}'),('Test recall',f'{T["recall"]:.1%}')])
    a,b=st.columns(2)
    with a:
        st.subheader('Churn by contract');st.bar_chart(pd.crosstab(D.Contract,D.Churn,normalize='index'),color=['#A8B8D1','#D387B7'])
    with b:
        st.subheader('Customer distribution');st.bar_chart(D.Churn.value_counts(),color='#A17AB3')
    st.subheader('Decision workspace')
    for col, title, desc in zip(st.columns(3), ['Customer intelligence','Retention queue','Revenue simulator'], ['Score a single account and compare scenarios.','Rank accounts and allocate outreach capacity.','Estimate revenue exposure and campaign costs.']):
        with col:
            st.markdown('**'+title+'**');st.caption(desc)
            st.button('Open '+title,key='go_'+title,on_click=lambda p=title: st.session_state.update(workspace=p),use_container_width=True)
    st.subheader('Customer portfolio')
    fig=px.histogram(D,x='tenure',color='Churn',nbins=24,barmode='overlay',opacity=.75,color_discrete_map={'Yes':'#D387B7','No':'#A8B8D1'})
    fig.update_layout(height=330,margin=dict(l=10,r=10,t=10,b=10),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig,use_container_width=True)
    st.caption('Dataset charts are descriptive, not independent test results.')
elif page=='Customer intelligence':
    hero('Customer intelligence','Explore an individual account and compare hypothetical changes.')
    vals={}; groups=[('Account',['tenure','MonthlyCharges','TotalCharges','Contract','PaperlessBilling','PaymentMethod']),('Connectivity',['PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport']),('Profile',['StreamingTV','StreamingMovies','gender','SeniorCitizen','Partner','Dependents'])]
    for col,(title,fields) in zip(st.columns(3),groups):
        with col:
            st.subheader(title)
            for c in fields:
                d=meta['defaults'][c]
                if c in meta['num_cols']: vals[c]=st.number_input(c,min_value=0.,value=float(d))
                else: vals[c]=st.selectbox(c,meta['cat_values'][c],index=meta['cat_values'][c].index(d))
    row=pd.DataFrame([vals]); p=float(scores(row)[0]);warnings_for(row)
    metrics([('Churn risk score',f'{p:.1%}'),('Decision threshold',f'{THR:.0%}'),('Decision','Contact' if p>=THR else 'Monitor')]);st.progress(p)
    st.subheader('Suggested outreach');st.write(recommend(vals) if p>=THR else 'Routine service monitoring.')
    st.subheader('What-if studio');a,b,c=st.columns(3)
    alt=vals.copy();alt['Contract']=a.selectbox('Alternative contract',meta['cat_values']['Contract'],index=meta['cat_values']['Contract'].index(vals['Contract']),key='altcontract');alt['MonthlyCharges']=b.number_input('Alternative monthly charge',min_value=0.,value=float(vals['MonthlyCharges']));alt['TechSupport']=c.selectbox('Alternative support',meta['cat_values']['TechSupport'],index=meta['cat_values']['TechSupport'].index(vals['TechSupport']),key='altsupport')
    altrow=pd.DataFrame([alt]);q=float(scores(altrow)[0]);warnings_for(altrow);metrics([('Original score',f'{p:.1%}'),('Scenario score',f'{q:.1%}'),('Score change',f'{(q-p)*100:+.1f} pp')]);st.caption('Model sensitivity only, not a causal estimate of intervention effectiveness. Historical total charges remain unchanged.')
elif page in ['Retention queue','Revenue simulator']:
    hero(page,'Upload unseen accounts for operational use, or explore the historical sample.')
    with st.expander('Data source · historical sample or upload CSV',expanded=False):
        up=st.file_uploader('Customer CSV',type='csv')
    try: df=pd.read_csv(up) if up else D.copy()
    except Exception as e: st.error(f'Cannot read CSV: {e}');st.stop()
    st.caption('Source: uploaded accounts' if up else 'Source: IBM historical sample · demonstration only')
    missing=set(F)-set(df.columns)
    if missing: st.error('Missing columns: '+', '.join(sorted(missing)));st.stop()
    if df.empty: st.warning('No records.');st.stop()
    warnings_for(df,historical=not bool(up));out=df.copy();out['risk_score']=scores(df);out['monthly_revenue_exposure']=out.risk_score*pd.to_numeric(out.MonthlyCharges,errors='coerce').fillna(0);out=out.sort_values('risk_score',ascending=False)
    flagged=out[out.risk_score>=THR];budget=st.slider('Maximum customers to contact',0,len(out),min(100,len(out)));queue=flagged.head(budget).copy();queue['suggested_action']=queue.apply(recommend,axis=1)
    metrics([('Accounts',f'{len(out):,}'),('Flagged',f'{len(flagged):,}'),('Selected',f'{len(queue):,}'),('Monthly exposure proxy',f'${queue.monthly_revenue_exposure.sum():,.0f}')])
    if page=='Retention queue':
        st.subheader('Prioritized outreach')
        qcols=[c for c in ['customerID','risk_score','Contract','MonthlyCharges','monthly_revenue_exposure','suggested_action'] if c in queue]
        st.dataframe(queue[qcols],use_container_width=True,hide_index=True,column_config={'risk_score':st.column_config.ProgressColumn('Risk score',min_value=0,max_value=1,format='%.2f'),'monthly_revenue_exposure':st.column_config.NumberColumn('Monthly exposure',format='$%.2f')});st.download_button('Export prioritized queue',queue.to_csv(index=False),'retention_queue.csv','text/csv')
    else:
        cost=st.number_input('Outreach cost per customer ($)',min_value=0.,value=5.);effect=st.slider('Assumed share of would-be churners retained (%)',0,100,20)/100;months=st.slider('Revenue horizon (months)',1,12,3);gross=queue.monthly_revenue_exposure.sum()*effect*months;expense=len(queue)*cost
        metrics([('Scenario retained revenue',f'${gross:,.0f}'),('Outreach expense',f'${expense:,.0f}'),('Net revenue proxy',f'${gross-expense:,.0f}')]);st.caption('Illustrative assumptions, not measured campaign uplift or profit; excludes margins, discounts and other costs.')
        curve=pd.DataFrame({'Retention assumption (%)':np.arange(0,101,5)})
        curve['Net revenue proxy ($)']=queue.monthly_revenue_exposure.sum()*curve['Retention assumption (%)']/100*months-expense
        st.subheader('Scenario sensitivity');st.line_chart(curve.set_index('Retention assumption (%)'),color='#A17AB3')
elif page=='Data explorer':
    hero('Data explorer','Inspect the original IBM sample and observed customer segments.')
    field=st.selectbox('Segment',meta['cat_cols']);st.bar_chart(pd.crosstab(D[field],D.Churn,normalize='index'),color=['#A8B8D1','#D387B7']);st.dataframe(D.head(200));st.download_button('Download source CSV',(ROOT/'data/Telco-Customer-Churn.csv').read_bytes(),'Telco-Customer-Churn.csv');st.caption('Source: IBM Telco Customer Churn sample. Real-world provenance should be confirmed with instructor.')
elif page=='Model laboratory':
    hero('Model laboratory','Compare original held-out metrics without retraining or changing selection.')
    m=csv('model_comparison.csv');st.bar_chart(m.set_index('model')[['test_roc_auc','test_recall','test_f1']],color=['#A17AB3','#D387B7','#AFD5E4']);st.dataframe(m[['model','cv_auc','test_roc_auc','test_precision','test_recall','test_f1','test_cost']]);st.subheader('Final confusion matrix');st.table(pd.DataFrame([[T['tn'],T['fp']],[T['fn'],T['tp']]],index=['Actual stay','Actual churn'],columns=['Predict stay','Predict churn']))
elif page=='Experiment library':
    hero('Experiment library','Original controlled experiments and reproducibility evidence.')
    options={'01 Scaling':'exp1_scaling.csv','02 Feature reduction':'exp2_feature_reduction.csv','03 Validation curves':'exp3_validation_curves.csv','04 Cost sensitivity':'cost_sensitivity.csv','05 Robustness':'exp5_robustness.csv','KNN verification':'knn_verification.csv','Calibration':'calibration.csv','Failure cases':'failure_cases.csv'};choice=st.selectbox('Experiment',list(options));st.dataframe(csv(options[choice]));st.download_button('Download results',(ROOT/'results'/options[choice]).read_bytes(),options[choice]);
    with st.expander('Original figures'):
        for f in sorted((ROOT/'results/figures').glob('*.png')): st.image(str(f),caption=f.stem)
else:
    hero('Model card','Transparent decision rules and deployment limitations.')
    st.write(meta['model'],meta['calibration']);st.json(T);st.markdown('**Limitations:** single snapshot; temporal drift untested; cost ratio assumed; modest precision; missing and unseen values reduce reliability; demographic features require fairness review. Scores are calibrated estimates, not guarantees. No campaign outcomes are available.');st.markdown('**Original source:** https://github.com/IBM/telco-customer-churn-on-icp4d');st.caption('Original report is preserved; new interface features are documented separately.')
