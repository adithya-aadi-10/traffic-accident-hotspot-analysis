import tensorflow as tf,numpy as np,zipfile,csv,io,math
from tensorflow.keras import layers as L
from pathlib import Path
import sys, tempfile, pandas as pd
temp = tempfile.TemporaryDirectory()
root = Path(temp.name)
z=zipfile.ZipFile(sys.argv[1])
for split in ['test','train']:
    z.extract('X_'+split+'_spatiotemporal_seq.npy', root)
with zipfile.ZipFile(io.BytesIO(z.read("basepaper_best_multitask_model.keras"))) as weights:
    weights.extract("model.weights.h5",root)
def rows(name):return list(csv.DictReader(io.StringIO(z.read('basepaper_'+name+'.csv').decode())))
names=[r['selected_feature'] for r in rows('10_selected_features')]
def group(r):
 k=r['encoded_column_name'].split('__',1)[1]
 idx=[i for i,n in enumerate(names) if k==n or k.startswith(n+'_')]
 assert len(idx)==1
 return idx[0]
ix=[group(r) for r in rows('selected_encoded_columns')]
print(names,np.bincount(ix))
inp=L.Input((10,136))
x=L.MaxPooling1D(2)(L.Conv1D(64,3,padding='same',activation='relu')(inp))
x=L.Bidirectional(L.LSTM(100,return_sequences=True))(x)
x=L.LayerNormalization()(L.Add()([x,L.MultiHeadAttention(num_heads=2,key_dim=32)(x,x)]))
x=L.Dense(128,activation='relu')(L.GlobalAveragePooling1D()(x))
model=tf.keras.Model(inp,[L.Dense(1,activation='sigmoid')(x),L.Dense(4,activation='softmax')(x)])
model.load_weights(root / 'model.weights.h5')
@tf.function(input_signature=[tf.TensorSpec([None,10,136],tf.float32)])
def predict(x):return tf.concat(model(x,training=False),1)
def seq(k):return np.load(root / ('X_'+k+'_spatiotemporal_seq.npy'),mmap_mode='r')
test,train=seq('test'),seq('train')
rng=np.random.default_rng(42)
indices=rng.choice(len(test),50,replace=False)
bg=train[rng.choice(len(train),16,replace=False)]
truth=np.column_stack([np.load(io.BytesIO(z.read('basepaper_test_'+task+'_probability.npy'))) for task in ['risk','severity']])
assert len(test)==len(truth)
cpu=np.vstack([predict(test[i:i+2048]).numpy() for i in range(0,len(test),2048)])
err=abs(cpu-truth).max()
print('deltas',np.quantile(abs(cpu-truth),[.5,.99,1],axis=0),'labels',np.sum((cpu[:,0]>=.5)!=(truth[:,0]>=.5)),np.sum(cpu[:,1:].argmax(1)!=truth[:,1:].argmax(1)))
print('sample',abs(cpu[indices]-truth[indices]).max())
print('max error',err)
assert err<0.001
mask=(np.arange(1024)[:,None]>>np.arange(10))&1
m=mask[:,None,ix].astype(bool)
phi=np.zeros((10,1024))
for j in range(10):
 a=np.where(mask[:,j]==0)[0];w=[1/(10*math.comb(9,int(k))) for k in mask[a].sum(axis=1)]
 phi[j,a]=-np.array(w);phi[j,a+2**j]=w
base=predict(bg).numpy().mean(axis=0)
values=[]
for i,k in enumerate(indices):
 v=np.zeros((1024,5))
 for b in bg:
  v+=predict(np.where(m,test[k],b)).numpy()/len(bg)
 values.append(phi@v)
 if i%5==0:print('explained',i+1)
values=np.array(values)
error=np.abs(values.sum(axis=1)+base-cpu[indices]).max()
print('reconstruction',error);assert error<1e-5

labels = ['Vehicle 2 factor','Humidity','Mean speed limit','Borough','ZIP code','Vehicle 1 factor','Time of day','Weekend','Latitude','Day of week']
assert names == ['CONTRIBUTING FACTOR VEHICLE 2','humidity_percent','mean_speed_limit','BOROUGH','ZIP CODE','CONTRIBUTING FACTOR VEHICLE 1','time_category','is_weekend','LATITUDE','day_of_week']
i=np.abs(values).mean(axis=0)
d=pd.DataFrame({'Feature':labels,'Risk':i[:,0],'Severity':i[:,1:].mean(axis=1)})
for j in range(4): d['Class '+str(j)]=i[:,j+1]
d.to_csv('data/extension_shap.csv',index=False)
np.savetxt('data/extension_cases.csv',np.column_stack((np.tile(base,(50,1)),cpu[indices],values.reshape(50,50))),delimiter=',',fmt='%.10g')
