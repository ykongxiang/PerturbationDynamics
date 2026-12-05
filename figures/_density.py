"""Rebuild population densities from frozen within-lineage PC coordinates."""
import numpy as np
from matplotlib.colors import to_rgb
from scipy.ndimage import gaussian_filter


def density_fields(data,n=480):
    """One shared grid/bandwidth per lineage, per-cell-normalized smoothed histograms.

    No PCA or classifier is fitted here. Limits pool every cloud at quantiles
    0.001/0.999 with 12% padding; bandwidth is 5% of the shared axis ranges.
    """
    xy=data[['pc1','pc2']].to_numpy(dtype=float)
    lo,hi=np.quantile(xy,[.001,.999],axis=0)
    pad=(hi-lo)*.12;lo-=pad;hi+=pad
    fields={}
    for method,rows in data.groupby('method',sort=False):
        h,_,_=np.histogram2d(rows.pc1,rows.pc2,bins=n,range=[[lo[0],hi[0]],[lo[1],hi[1]]])
        fields[method]=gaussian_filter(h.T,n*.05,mode='constant')/len(rows)
    return lo,hi,fields


def rgba(field,vmax,color,*,gamma=.6,edge=.035,strength=1):
    c=np.array(to_rgb(color));pale=1+(c-1)*.28;deep=c*.62
    t=np.clip(field/vmax,0,1)**gamma
    rgb=np.where((t<.55)[...,None],pale+(c-pale)*(t/.55)[...,None],
                 c+(deep-c)*((t-.55)/.45)[...,None])
    return np.dstack([rgb,strength*np.clip((t-edge)/.12,0,1)])


def draw(data,ax):
    from ._marks import facets
    from .style import METHOD
    methods=['measured drug','Kairos','ChemCPA','PRnet']
    colors={'measured drug':'#4182A4','Kairos':METHOD['Kairos'],'ChemCPA':'#A76283','PRnet':'#7A7B78'}
    lineages=['A549','THP-1']
    axes=facets(ax,2,4,left=.06,right=.99,bottom=.16,top=.90,dx=.025,dy=.10)
    for row,lineage in enumerate(lineages):
        part=data[data.cell_line.eq(lineage)]
        lo,hi,fields=density_fields(part)
        vmax=max(z.max() for z in fields.values())
        extent=(lo[0],hi[0],lo[1],hi[1])
        control=rgba(fields['measured control'],vmax,'#E2DCCF',gamma=.7,edge=.03,strength=.9)
        for col,method in enumerate(methods):
            a=axes[row*4+col]
            a.set_facecolor('#F6F5F2')
            a.imshow(control,extent=extent,origin='lower',aspect='auto',interpolation='none')
            a.imshow(rgba(fields[method],vmax,colors[method]),extent=extent,origin='lower',aspect='auto',interpolation='none',zorder=3)
            x=np.linspace(lo[0],hi[0],fields[method].shape[1]);y=np.linspace(lo[1],hi[1],fields[method].shape[0])
            a.contour(x,y,fields['measured control'],levels=[.1*vmax],colors=['#B3AA97'],linewidths=.5,zorder=2)
            if method!='measured drug':a.contour(x,y,fields['measured drug'],levels=[.1*vmax],colors=['#4182A4'],linestyles='--',linewidths=.65,zorder=4)
            a.text(.97,.94,f'n = {part.method.eq(method).sum():,}',ha='right',va='top',transform=a.transAxes,fontsize=8)
            a.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xticks=[],yticks=[])
            if row==0:a.set_title('Measured' if method=='measured drug' else method,color=colors[method])
            if col==0:a.set_ylabel(lineage)
            for spine in a.spines.values():spine.set_visible(False)
    a=axes[4]
    a.annotate('',(.18,.08),(.05,.08),xycoords='axes fraction',arrowprops={'arrowstyle':'->','lw':.7})
    a.annotate('',(.05,.3),(.05,.08),xycoords='axes fraction',arrowprops={'arrowstyle':'->','lw':.7})
    a.text(.2,.08,'PC1',transform=a.transAxes,fontsize=7,va='center')
    a.text(.05,.32,'PC2',transform=a.transAxes,fontsize=7,ha='center')
    ax.text(.06,.04,'Within-lineage PC1/PC2 · grey, measured control · dashed blue, measured treated extent\n512 generated cells per method',transform=ax.transAxes,fontsize=8)
