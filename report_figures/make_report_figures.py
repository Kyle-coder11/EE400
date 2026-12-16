import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
PF='/mnt/project-files'; OUT='/home/user/report/fig'
R3=json.load(open(f'{PF}/milestone3_v2/outputs_m3v2/results.json'))
R5=json.load(open(f'{PF}/milestone5_v4/outputs_m5v3/results.json'))
DROP=json.load(open(f'{PF}/milestone5_v4/outputs_m5v3/zsc_drop_catchall.json'))
LSA=json.load(open(f'{PF}/final_presentation/build_scripts/lsa_vs_nmf.json'))
lda=pd.read_csv(f'{PF}/milestone4_v2/outputs_m4/lda_k_sweep_summary.csv')
nmf=pd.read_csv(f'{PF}/milestone4_v2/outputs_m4/nmf_k_sweep.csv')
plt.rcParams.update({'font.family':'Liberation Serif','font.size':9,'axes.titlesize':9,'axes.labelsize':9,
 'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'lines.linewidth':1.2,'lines.markersize':3.5,'axes.linewidth':0.6})
K,G,L='#000000','#555555','#a0a0a0'
def save(f,n): f.savefig(f'{OUT}/{n}.png',dpi=400,bbox_inches='tight',pad_inches=0.02,facecolor='white'); plt.close(f)

# ---------- Fig 1 workflow ----------
fig=plt.figure(figsize=(3.5,4.0)); ax=fig.add_axes([0,0,1,1]); W,H=3.5,4.0
ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
def box(x,y,w,h,txt,fs=8.6,lw=0.7,fc='white'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.04',fc=fc,ec=K,lw=lw))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,linespacing=1.08)
def arr(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=7,color=K,lw=0.7,shrinkA=0,shrinkB=0))
X0,X1=0.36,3.46; CW=X1-X0; CX=X0+CW/2
for name,y0,y1,fc in [('1. Prepare',2.98,4.0,'#ececec'),('2. Explore',1.86,2.98,'#ffffff'),('3. Classify',0.86,1.86,'#ececec'),('4. Synthesize',0.0,0.86,'#ffffff')]:
    ax.add_patch(plt.Rectangle((0,y0),W,y1-y0,fc=fc,ec='none'))
    ax.text(0.15,(y0+y1)/2,name,rotation=90,ha='center',va='center',fontsize=9,weight='bold')
box(X0,3.66,CW,0.28,'Billboard Year-End Hot 100 lyrics, 2000–2024 (2,500 slots)')
arr(CX,3.66,CX,3.58)
box(X0,3.30,CW,0.28,'Clean; split 2,221 songs into 14,149 stanzas')
hw=(CW-0.12)/2
arr(X0+hw/2,3.30,X0+hw/2,3.22); arr(X1-hw/2,3.30,X1-hw/2,3.22)
box(X0,3.04,hw,0.18,'Words: stop list, TF-IDF',fs=8.4,fc='#ececec')
box(X1-hw,3.04,hw,0.18,'Raw text: embeddings',fs=8.4,fc='#ececec')
bw=(CW-3*0.08)/4
mods=['k-means\n(LSA)','LDA\n(songs)','NMF and\nLSA','BERTopic\n(Qwen3)']
for i,m in enumerate(mods):
    x=X0+i*(bw+0.08); box(x,2.50,bw,0.38,m,fs=8.4)
    src=X0+hw/2 if i<3 else X1-hw/2
    ax.add_patch(FancyArrowPatch((src,3.04),(x+bw/2,2.88),arrowstyle='-|>',mutation_scale=6,color=K,lw=0.6,shrinkA=0,shrinkB=0))
    arr(x+bw/2,2.50,x+bw/2,2.38)
box(X0,1.96,CW,0.42,'Choose k: internal metric, C$_v$ coherence,\ndiversity, and reading topics and stanzas')
arr(CX,1.96,CX,1.76)
box(X0,1.42,CW,0.34,'Codebook: 6 themes + Other, with topic words')
arr(CX,1.42,CX,1.34)
box(X0,0.94,1.47,0.40,'Zero-shot NLI or\nembedding similarity',fs=8.4)
box(X1-1.47,0.94,1.47,0.40,'150 hand labels: 30 pilot,\n120 held-out test',fs=8.4)
arr(X0+1.47,1.14,X1-1.47,1.14)
arr(CX,0.94,CX,0.80)
box(X0,0.46,CW,0.34,'Compare models; F1, kappa, false positives')
arr(CX,0.46,CX,0.40)
box(X0,0.08,CW,0.32,'Map themes to Christenson et al. categories')
save(fig,'fig1_workflow')

# ---------- Fig 2 model selection ----------
fig,axs=plt.subplots(2,2,figsize=(3.5,3.3)); fig.subplots_adjust(hspace=0.62,wspace=0.42)
a=axs[0,0]; wc=pd.DataFrame(R3['whole_corpus']['sweep']); sb=pd.DataFrame(R3['subset_sweep'])
a.plot(wc.k,wc.silhouette,'o--',color=L,mfc='white',label='all stanzas'); a.plot(sb.k,sb.silhouette,'s-',color=K,label='similar 24%')
a.axvline(20,color=G,lw=0.6,ls=':'); a.set_xlabel('k'); a.set_ylabel('silhouette (↑)'); a.set_title('(a) k-means'); a.legend(frameon=False,loc='lower right',bbox_to_anchor=(1.02,0.28),handlelength=1.6,borderaxespad=0.1,fontsize=7.5)
a.set_ylim(0,0.5)
a=axs[0,1]
for u,st,c in [('song','s-',K),('stanza','o--',L)]:
    d=lda[lda.unit==u]; a.plot(d.k,d.c_v,st,color=c,mfc='white' if u=='stanza' else c,label=u+'s')
a.axvline(6,color=G,lw=0.6,ls=':'); a.set_xlabel('k'); a.set_ylabel('C$_v$ (↑)'); a.set_title('(b) LDA'); a.legend(frameon=False,handlelength=1.6,borderaxespad=0.1)
a=axs[1,0]; n=nmf[nmf.k<=16]
a.plot(n.k,n.c_v,'s-',color=K,label='NMF C$_v$'); a.plot(n.k,n.stability,'o--',color=L,mfc='white',label='NMF stability')
lk=[6,8,10]; a.plot(lk,[LSA[str(k)]['lsa_cv'] for k in lk],'^',color=G,ms=4.5,label='LSA C$_v$')
a.axvline(8,color=G,lw=0.6,ls=':'); a.set_xlabel('k'); a.set_ylabel('score (↑)'); a.set_title('(c) NMF and LSA'); a.set_ylim(0.3,0.8)
a.legend(frameon=False,ncol=1,loc='upper right',handlelength=1.6,borderaxespad=0.1,fontsize=7.5)
a=axs[1,1]; sw=pd.DataFrame(R5['bertopic']['sweep']); s10=sw[sw.min_samples==10]
a.plot(s10.min_cluster_size,s10.c_v,'s-',color=K)
for r in s10.itertuples():
    if r.min_cluster_size!=240: a.annotate(str(r.topics),(r.min_cluster_size,r.c_v),xytext=(6 if r.min_cluster_size==40 else 0,4),textcoords='offset points',ha='center',fontsize=7.5)
a.axvline(120,color=G,lw=0.6,ls=':'); a.set_xlabel('min. cluster size'); a.set_ylabel('C$_v$ (↑)'); a.set_title('(d) BERTopic'); a.set_ylim(0.355,0.41)
for a in axs.flat: a.tick_params(length=2)
save(fig,'fig2_selection')

# ---------- Fig 3 coverage ----------
cov=R5['compare']['coverage']; rows=list(cov['k-means'])
nice={'Hip-hop: money & status':'Hip-hop: money, status','Imagery (light, fire, night)':'Imagery (rain, fire)'}
models=['k-means','LDA','NMF','BERTopic']
zsc={'Hip-hop: money & status':'Money & status','Romantic love':'Romantic love','Heartbreak & leaving':'Heartbreak','Partying & dancing':'Partying','Sex & desire':'Sex & desire','Struggle & escape':'Personal struggle'}
fig,a=plt.subplots(figsize=(3.5,2.55))
for i,r in enumerate(rows):
    y=len(rows)-1-i
    if i%2==0: a.axhspan(y-0.5,y+0.5,color='#f0f0f0',lw=0,zorder=0)
    for j,m in enumerate(models):
        v=cov[m][r]
        if v=='clear': a.plot(j,y,'o',ms=7.5,color=K)
        elif v=='mixed': a.plot(j,y,'o',ms=7.5,mfc='white',mec=K,mew=0.9); a.plot(j,y,marker=matplotlib.markers.MarkerStyle('o',fillstyle='left'),ms=7.5,color=K,mew=0)
        else: a.plot(j,y,'.',ms=2,color=L)
    a.text(4.0,y,'✓' if r in zsc else '–',ha='center',va='center',fontsize=9,family='DejaVu Sans')
a.set_yticks(range(len(rows))); a.set_yticklabels([nice.get(r,r) for r in rows[::-1]],fontsize=8.5)
a.set_xticks(range(5)); a.set_xticklabels(models+['ZSC'],fontsize=8.5); a.xaxis.tick_top()
a.set_xlim(-0.5,4.5); a.set_ylim(-0.6,len(rows)-0.4); a.tick_params(length=0)
for s in a.spines.values(): s.set_visible(False)
a.plot([],[],'o',ms=6,color=K,label='clear'); a.plot([],[],marker=matplotlib.markers.MarkerStyle('o',fillstyle='left'),ls='none',ms=6,color=K,mfc=K,mfcalt='white',mec=K,label='mixed'); a.plot([],[],'.',ms=3,color=L,label='not found')
a.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(0.35,-0.0),fontsize=8,handletextpad=0.3,columnspacing=1.0)
save(fig,'fig3_coverage')

# ---------- Fig 4 ZSC per theme + catch-all ----------
Z=R5['zero_shot']; th=['Romantic love','Heartbreak','Partying','Money & status','Sex & desire','Personal struggle','Other']
best=[Z['best_per_class'][t]['f1'] for t in th]; base=[Z['week10_per_class'][t]['f1'] for t in th]
fig,(a,b)=plt.subplots(2,1,figsize=(3.5,3.55),gridspec_kw={'height_ratios':[1.25,1]}); fig.subplots_adjust(hspace=0.75)
x=np.arange(len(th)); w=0.38
a.bar(x-w/2,base,w,color='white',edgecolor=K,lw=0.6,hatch='////',label='BART, plain labels')
a.bar(x+w/2,best,w,color='#303030',label='DeBERTa, topic words')
a.set_xticks(x); a.set_xticklabels(['Love','Heartbr.','Party','Money','Sex','Struggle','Other'],fontsize=7.8)
a.set_ylabel('test F1 (↑)'); a.set_ylim(0,1); a.legend(frameon=False,ncol=2,loc='upper left',fontsize=7.8,handlelength=1.4,borderaxespad=0)
a.set_title('(a) F1 per theme, 120 test stanzas',pad=10)
conds=[('DeBERTa | all stanzas','All 7\nthemes'),('DeBERTa | without Other','No\nOther'),('DeBERTa | without Romantic love','No Romantic\nlove'),('DeBERTa | without Other and love','Neither')]
mac=[DROP[c]['macro'] for c,_ in conds]; kap=[DROP[c]['kappa'] for c,_ in conds]
x=np.arange(4)
b.bar(x-w/2,mac,w,color='#303030',label='macro F1'); b.bar(x+w/2,kap,w,color='white',edgecolor=K,lw=0.6,hatch='....',label="Cohen's $\\kappa$")
b.axhline(0.70,color=K,lw=0.6,ls='--'); b.axhline(0.60,color=G,lw=0.6,ls=':')
b.text(3.42,0.70,'F1 goal',fontsize=7.2,va='center',ha='left',bbox=dict(fc='white',ec='none',pad=0.5)); b.text(3.42,0.585,'$\\kappa$ goal',fontsize=7.2,va='center',ha='left',bbox=dict(fc='white',ec='none',pad=0.5)); b.set_xlim(-0.55,4.05)
b.set_xticks(x); b.set_xticklabels([f'{l}\n(n={DROP[c]["n_test"]})' for c,l in conds],fontsize=7.6); b.set_ylim(0,1); b.set_ylabel('score (↑)')
b.legend(frameon=False,ncol=2,loc='upper left',fontsize=7.8,handlelength=1.4,borderaxespad=0); b.set_title('(b) DeBERTa without the catch-all themes',pad=10)
for t in (a,b): t.tick_params(length=2)
save(fig,'fig4_zsc')

# ---------- Fig 5 confusion ----------
cm=np.array(Z['best_cm']); short=['Love','Heartbr.','Party','Money','Sex','Struggle','Other']
fig,a=plt.subplots(figsize=(3.3,2.75))
rn=cm/cm.sum(1,keepdims=True)
a.imshow(rn,cmap='Greys',vmin=0,vmax=1.15)
for i in range(7):
    for j in range(7):
        if cm[i,j]: a.text(j,i,cm[i,j],ha='center',va='center',fontsize=8.5,color='white' if rn[i,j]>0.55 else K)
a.set_xticks(range(7)); a.set_xticklabels(short,rotation=40,ha='right',fontsize=8); a.set_yticks(range(7)); a.set_yticklabels([f'{s} ({cm[i].sum()})' for i,s in enumerate(short)],fontsize=8)
a.set_xlabel('predicted by zero-shot'); a.set_ylabel('hand label (count)')
for s in a.spines.values(): s.set_visible(False)
a.tick_params(length=0)
save(fig,'fig5_confusion')
print('ok')
