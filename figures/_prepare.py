"""Derive display marks from scientific tables, keeping layout out of Source Data."""
from functools import wraps
import numpy as np
import pandas as pd

PROGRAMME = {
    'E2F_TARGETS':'E2F', 'G2M_CHECKPOINT':'G2/M', 'MYC_TARGETS_V1':'MYC',
    'MTORC1_SIGNALING':'mTORC1', 'UNFOLDED_PROTEIN_RESPONSE':'UPR',
    'P53_PATHWAY':'p53', 'TNFA_SIGNALING_VIA_NFKB':'TNFα', 'HYPOXIA':'Hypoxia',
    'CHOLESTEROL_HOMEOSTASIS':'Chol.', 'ESTROGEN_RESPONSE_EARLY':'ER early',
    'KRAS_SIGNALING_UP':'KRAS up', 'OXIDATIVE_PHOSPHORYLATION':'OXPHOS',
    'INTERFERON_GAMMA_RESPONSE':'IFNγ', 'INTERFERON_ALPHA_RESPONSE':'IFNα',
    'INFLAMMATORY_RESPONSE':'Inflam.', 'APOPTOSIS':'Apoptosis',
    'EPITHELIAL_MESENCHYMAL_TRANSITION':'EMT',
}


def _positions(data, keys, width=.15):
    """Deterministic display jitter; scientific identifiers stay in the input table."""
    return data.groupby(keys,sort=False,dropna=False).cumcount().groupby(
        [data[k] for k in keys],sort=False,dropna=False).transform(
            lambda s: np.linspace(-width,width,len(s)) if len(s)>1 else np.zeros(1))


def _benchmark(data, figure, panel):
    d=data.copy()
    # Stable facet order follows the manuscript's metrics and datasets.
    metric_order = ['ΔPCC','MSE','DEG ΔPCC','DEG MSE'] if figure=='fig3' else ['ΔPCC','MMD²']
    pieces=[]
    for dataset in d.dataset.unique():
        for metric in metric_order:
            rows=d[d.dataset.eq(dataset)&d.metric.eq(metric)].copy()
            if rows.empty:continue
            name=metric+(' ↑' if 'PCC' in metric else ' ↓')
            if figure=='fig4':name=dataset+' · '+name
            rows['metric']=name
            rows['mark']=rows.statistic.map({'macro_mean':'Bar','stratum':'Point'})
            rows['position']=2.5
            points=rows.mark.eq('Point')
            if points.any():rows.loc[points,'position']=2.5+_positions(rows.loc[points],['method'],1.5)
            rows['annotation']=np.nan
            rows['over_limit']=0
            if figure=='fig3' and panel=='c' and 'MSE' in metric:
                cap=4.46843 if metric=='MSE' else 5.87573
                clipped=rows.mark.eq('Bar')&rows.value.gt(cap)
                rows.loc[clipped,'over_limit']=1
                rows.loc[clipped,'annotation']=rows.loc[clipped,'value'].map(lambda x:f'{x:.1f}')
                # Clip only the drawn bar; retain the actual scientific value in the CSV.
                rows.loc[clipped,'value']=np.nan
            scores=d[d.dataset.eq(dataset)&d.metric.eq(metric)&d.statistic.eq('macro_mean')].set_index('method').value
            published=scores.drop(index=['Kairos','LinearTime','MLP','Train Mean'],errors='ignore').dropna()
            if len(published) and 'Kairos' in scores:
                higher='PCC' in metric
                reference=published.max() if higher else published.min()
                gain=100*((scores['Kairos']/reference-1) if higher else (1-scores['Kairos']/reference))
                label=(f'{scores["Kairos"]/reference:.1f}×' if figure=='fig4' and panel=='c' and gain>=100
                       else f'+{gain:.1f}%' if abs(gain)<10 else f'+{gain:.0f}%')
                rows=pd.concat([rows,pd.DataFrame([dict(metric=name,method='Kairos',mark='Label',annotation=label)])],ignore_index=True)
            pieces.append(rows)
    return pd.concat(pieces,ignore_index=True)


def prepare(figure,panel,data):
    """Convert a scientific panel table to transient renderer coordinates."""
    if 'table' not in data:
        return data
    d=data.copy()
    if figure in ('fig3','fig4') and panel in 'bc':return _benchmark(d,figure,panel)
    if figure=='fig1':
        if panel=='b':
            d=d.rename(columns={'cell_line':'group','pc1':'x','pc2':'y'})
            d['mark']=d.statistic.map({'project':'Project arrow','equal_project_mean':'Mean arrow'})
            d.loc[d.time_h.eq(6),'mark']='Early response';d.loc[d.time_h.eq(24),'mark']='Late response'
            d['pair']=d.perturbation_id
        elif panel in 'cef':
            d=d.rename(columns={'cell_line':'group','value':'x'})
            centers={'MCF7':3.6,'A549':1.95,'VCaP':.3}
            d['y']=d.group.map(centers)
            d['mark']=d.statistic.map({'project':'Point','equal_project_mean':'Mean','null_95th_percentile':'Limit','estimate':'Mean'})
            if panel=='c':d['metric']=d.metric.map({'H':'Drift H','G':'Transfer Γ'})
            if panel=='f':
                d['metric']=d.component.map({'common':'Shared','specific':'Specific'})
                d['y']+=d.component.map({'common':-.12,'specific':.12})
            points=d.mark.eq('Point')
            if points.any():
                keys=['group']+(['metric'] if panel in 'cf' else [])
                d.loc[points,'y']+=_positions(d.loc[points],keys,.33)
        elif panel=='d':
            d=d.rename(columns={'cell_line':'group','programme_family':'band'})
            d['x']=pd.Categorical(d.programme,categories=d.programme.unique(),ordered=True).codes
            d['direction']=np.where(d.effect.ge(0),'up','down')
            # Marker area scales continuously within programme families.
            reference=d.groupby('band').effect.transform(lambda s:s.abs().max())
            d['size']=1+3*d.effect.abs()/reference
        elif panel in 'gh':
            d['mark']=d.statistic.map({'split_draw':'Point','split_median':'Median'})
            if panel=='g':d['view']=d['view'].replace({'Both, equal':'Both'})
        elif panel=='i':
            d=d.rename(columns={'row_class':'group','cosine_similarity':'cosine'})
            d['x']=pd.Categorical(d.column_entry,categories=d.column_entry.unique(),ordered=True).codes
            d['y']=pd.Categorical(d.row_entry,categories=d.row_entry.unique(),ordered=True).codes
        elif panel=='j':d['annotation']=d.mean_48h-d.mean_6h
    elif figure=='fig3':
        if panel=='d':
            d['programme']=d.programme.map(PROGRAMME)
            d['parent']=d.drug.where(d.table.eq('expression'))
            # R is the displayed correlation of these two expression vectors.
            d['annotation']=None
            for parent,rows in d[d.table.eq('expression')].groupby('parent',sort=False):
                r=np.corrcoef(rows.measured,rows.predicted)[0,1]
                d.loc[rows.index,'annotation']=f'r = {r:.2f}'
        elif panel=='e':
            d=d.rename(columns={'auroc':'value'})
            names=d.mechanism_programme.str.replace(' inhibitors','',regex=False).str.replace('Topo/MDM2','Topo/MDM2',regex=False)
            d['slot']=names+' · '+d.cell_line+' '+d.held_time_h.astype(int).astype(str)
            d['mark']='Tile'
            maximum=d.groupby('slot').value.transform('max')
            best=np.isclose(d.value,maximum,rtol=0,atol=1e-9)
            outlines=d[best].assign(mark='Outline')
            summaries=[]
            for method,rows in d.groupby('method',sort=False):
                mask=best[rows.index]
                winners=d.loc[best].groupby('slot').size()
                count=int((mask & rows.slot.map(winners).eq(1)).sum())
                for mark,value in [('Mean',rows.value.mean()),('Best including ties',int(mask.sum())),('Sole best',count)]:
                    summaries.append(dict(method=method,mark=mark,value=value,slot=np.nan))
            d=pd.concat([d,outlines,pd.DataFrame(summaries)],ignore_index=True)
        elif panel=='f':
            d=d.rename(columns={'cell_line':'cell'})
            d['programme']=d.programme.map(PROGRAMME)
            ids=d[['cell','perturbation_id','drug']].drop_duplicates()
            counts=ids.groupby(['cell','drug']).perturbation_id.transform('size')
            number=ids.groupby(['cell','drug']).cumcount()+1
            ids['parent']=ids.drug+np.where(counts.gt(1),' '+number.astype(str),'')
            d=d.merge(ids[['cell','perturbation_id','parent']],on=['cell','perturbation_id'],validate='many_to_one',sort=False)
            d['group']=np.where(d.drug_class.str.startswith('HDAC'),'HDAC','Topo')
            d['frame']=np.where(d.expected_sign_agreement_fraction.isna(),np.nan,
                                np.where(d.expected_sign_agreement_fraction.ge(.5),1,2))
            amplitude=d.assign(value=d.response_24h,series='Δ at 24 h',ring=d.measured_sign_support_fraction.ge(2/3).astype(int))
            timing=d.assign(value=d.half_change_time_h,series='t½ (h)',ring=0)
            d=pd.concat([amplitude,timing],ignore_index=True)
            d['series']=pd.Categorical(d.series,['Δ at 24 h','t½ (h)'],ordered=True)
            d=d.sort_values(['cell','series'],kind='stable')
        elif panel in 'ghi':d['mark']=d.statistic.map({'mean':'Bar','observation':'Point'})
    elif figure=='fig4':
        if panel=='e':
            d=d.rename(columns={'cell_line':'line','mmd2':'value'})
            d['time']=d.held_time_h.astype(int).astype(str)+' h'
            d['mark']=np.where(d.value.gt(.25),'Arrow','Point')
        elif panel=='f':
            d=d.rename(columns={'drug':'drug_entry'})
            d['drug_entry']=d.drug_entry.replace({'I-BET151-GSK1210151A':'I-BET151','PFI-1-PF-6405761':'PFI-1'})
            d['programme']=d.programme.map(PROGRAMME)
            d['frame']=np.where(d.expected_sign.isna(),np.nan,np.where(d.predicted_sign_agrees.eq(True),1,2))
            amplitude=d.assign(value=d.response_32h,series='Δ at 32 h',ring=d.measured_sign_supported.eq(True).astype(int),mask=np.nan)
            timing=d.assign(value=d.half_change_time_h,series='t½ (h)',ring=0,mask=np.where(d.half_change_time_h.isna(),1,np.nan))
            d=pd.concat([amplitude,timing],ignore_index=True)
        elif panel=='g':
            d=d.rename(columns={'precision_at_10':'value'})
            d['programme']=d.programme.map(PROGRAMME)
            d['mark']=d.table.map({'programmes':'Tile','summary':'Mean'})
        elif panel=='h':
            d=d.rename(columns={'mmd2':'value','unit_id':'line_index'})
            d['mark']=d.statistic.map({'mean':'Mean','observation':'Point'})
            d['group']=d.dataset+np.where(d.dataset.eq('dyngen-KO'),' · '+d.time_kind,'')
        elif panel=='i':
            d=d.groupby(['topology','method','time_h'],sort=False).mmd2.agg(value='mean',lower='min',upper='max').reset_index().rename(columns={'time_h':'time'})
    elif figure=='fig5':
        if panel=='a':
            d['metric']=d.metric.map({'enrichment':'Precision / random','auprc_ratio':'AUPRC / random','balanced_signed_accuracy':'Balanced sign accuracy'})
            d['topology']=d.topology.map({'linear':'Lin.','converging':'Conv.','cycle':'Cyc.','ALL':'All'})
            # Manuscript shows CI bands for the pooled precision curve only.
            d.loc[d.metric.eq('Precision / random')&d.topology.ne('All'),['ci_low','ci_high']]=np.nan
        elif panel=='b':
            d=d.rename(columns={'mean_rank':'value'})
            d['benchmark']=d.benchmark.map({'dyngen-static':'dyngen-static','BEELINE':'Experimental GRN'})
        elif panel=='c':
            d=d.rename(columns={'flow':'value'})
            d['case']=np.where(d.drug.eq('doxorubicin'),'Doxorubicin · A549 · 32 h','Nutlin-3 · MCF7 · 6–24 h')
            d['mark']=d.table.map({'sources':'Bar','edges':'Edge'})
            d['support']=d.collectri_supported.map({True:1,False:0})
            d.loc[d.table.eq('sources')&d.collectri_supported.eq(True),'source']+='*'
        elif panel=='d':
            d=d.rename(columns={'velocity_component':'axis'})
            d['annotation']=None
            for _,rows in d.groupby(['dataset','axis'],sort=False):
                ordered=rows.sort_values('value',ascending=False)
                if len(ordered)==2:
                    d.loc[ordered.index[0],'annotation']=f'{ordered.value.iloc[0]/ordered.value.iloc[1]:.1f}×'
            d['method']='delete top '+d.method+' edges'
        elif panel=='e':d['method']=d.method.map({'flow':'Flow','gradient×input':'Gradient × input','random':'Random','static |W|':'Static |W|'})
        elif panel=='f':
            share=d[d.table.eq('source_share')].iloc[0]
            d=d[d.table.eq('enrichment')].rename(columns={'odds_ratio':'value'})
            d['reference']=d.reference.map({'random':'matched random','static-W':'static |W|'})
            d['annotation']=None
            top=d[d.reference.eq('matched random')].sort_values('k').iloc[-1]
            notes=[f'Top-{top.k:g} edges vs matched random: OR = {top.value:.1f}',
                   f'KO source flow: {share.source_share_percent:.1f}% vs {share.uniform_share_percent:.2f}% uniform ({share.source_share_percent/share.uniform_share_percent:.0f}×)']
            d=pd.concat([d,pd.DataFrame({'annotation':notes})],ignore_index=True)
        elif panel=='g':d=d.rename(columns={'odds_ratio':'value'})
    return d


def scientific(figure,panel):
    def decorate(function):
        @wraps(function)
        def render(data,ax):
            return function(prepare(figure,panel,data),ax)
        return render
    return decorate
