"""Local browser app. Inputs are processed locally, not uploaded to GitHub."""
import io
import csv
import numpy as np
from PIL import Image
import streamlit as st
from sklearn.decomposition import PCA
from multimodal import PretrainedFeatures, extract
from cluster import cluster
from tempfile import TemporaryDirectory
from pathlib import Path

st.set_page_config(page_title='Adaptive multimodal clustering',layout='wide')
st.title('Adaptive multimodal clustering')
st.caption('Research prototype. Supply paired images and descriptions, or a feature NPZ. Cluster IDs are not class names.')
mode=st.radio('Input',['Paired feature NPZ','Images + captions CSV'])
data=st.file_uploader('Feature NPZ',type=['npz']) if mode=='Paired feature NPZ' else None
images=st.file_uploader('Images',type=['png','jpg','jpeg','webp'],accept_multiple_files=True) if mode!='Paired feature NPZ' else []
manifest=st.file_uploader('CSV with image,text columns (exact uploaded filename)',type=['csv']) if mode!='Paired feature NPZ' else None
k=st.number_input('Number of clusters',2,100,3)
neighbors=st.number_input('Neighbors',1,100,10)
epochs=st.number_input('Epochs',1,300,50)
device=st.selectbox('Device',['auto','cpu','cuda'])
if st.button('Run clustering'):
    try:
        if mode=='Paired feature NPZ':
            if data is None: raise ValueError('Upload an NPZ first.')
            with np.load(io.BytesIO(data.getvalue()),allow_pickle=False) as f:
                views=[f['x1'],f['x2']]; ids=f['ids'] if 'ids' in f else np.arange(len(views[0]))
                labels=f['y'] if 'y' in f else None
        else:
            if not images or manifest is None: raise ValueError('Upload images and CSV.')
            lookup={im.name:im for im in images}
            if len(lookup)!=len(images): raise ValueError('Image filenames must be unique.')
            rows=[]
            for i,r in enumerate(csv.DictReader(io.StringIO(manifest.getvalue().decode('utf-8-sig')))):
                name=r['image']
                with Image.open(io.BytesIO(lookup[name].getvalue())) as im:
                    rows.append((r.get('id') or str(i),im.convert('RGB'),r['text'],r.get('label') or ''))
            with st.spinner('Extracting CLIP/BERT features (first use downloads model weights)'):
                with TemporaryDirectory() as tmp:
                    v=extract(rows,PretrainedFeatures('both',device),8,Path(tmp)/'features.npz')
            views=[v['x1'],v['x2']]; ids=v['ids']; labels=v.get('y')
        if len(views[0])>2000: raise ValueError('Demo UI supports up to 2000 pairs; use CLI for larger batches.')
        if len(ids)!=len(views[0]): raise ValueError('Invalid IDs.')
        with st.spinner('Training and clustering'):
            pred,scores,features,history=cluster(views,int(k),int(neighbors),int(epochs),device=device,labels=labels)
        import pandas as pd
        df=pd.DataFrame({'id':ids,'cluster':pred,'view1_weight':features['weights'][:,0],'view2_weight':features['weights'][:,1]})
        xy=PCA(n_components=2).fit_transform(features['adaptive_gcn'])
        st.metric('Samples',len(df))
        st.json(scores)
        plot=pd.DataFrame({'PC1':xy[:,0],'PC2':xy[:,1],'Cluster':pred.astype(str)})
        st.scatter_chart(plot,x='PC1',y='PC2',color='Cluster')
        st.dataframe(df)
        st.download_button('Download assignments.csv',df.to_csv(index=False),'assignments.csv','text/csv')
    except Exception as e:
        st.error(str(e))
