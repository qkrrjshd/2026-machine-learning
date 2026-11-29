
import os
os.environ.setdefault('KERAS_BACKEND','jax')
import keras
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


df=pd.read_csv('wineqrev.csv')
X=df.iloc[:,:-1].to_numpy()
y=np.where(df.quality<=5,0,np.where(df.quality==6,1,2))
X_dev,X_test,y_dev,y_test=train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
X_train,X_val,y_train,y_val=train_test_split(X_dev,y_dev,test_size=.25,random_state=42,stratify=y_dev)
scaler=MinMaxScaler()
X_train=scaler.fit_transform(X_train).astype('float32')
X_val=scaler.transform(X_val).astype('float32')
X_test=scaler.transform(X_test).astype('float32')
print('Keras',keras.__version__,keras.backend.backend())
print('Data',df.shape,'Missing',df.isna().sum().sum(),'Classes',np.bincount(y))
print('Train/validation/test',len(y_train),len(y_val),len(y_test))

results=[]
for i,(n1,n2) in enumerate([(32,16),(64,32),(128,64)],1):
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    model=keras.Sequential([keras.Input(shape=(11,)),keras.layers.Dense(n1,activation='relu'),keras.layers.Dense(n2,activation='relu'),keras.layers.Dense(3,activation='softmax')])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.001),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    print(f'Experiment {i}: {n1}/{n2}',flush=True)
    history=model.fit(X_train,y_train,validation_data=(X_val,y_val),epochs=50,batch_size=32,verbose=2)
    vl,va=model.evaluate(X_val,y_val,verbose=0)
    tl,ta=model.evaluate(X_test,y_test,verbose=0)
    results.append(dict(experiment=i,neurons=f'{n1}/{n2}',params=model.count_params(),val_accuracy=float(va),test_accuracy=float(ta),test_loss=float(tl)))
    pd.DataFrame(history.history).to_csv(f'history_{i}.csv',index=False)
    print(results[-1],flush=True)

summary=pd.DataFrame(results)
summary.to_csv('results.csv',index=False)
print(summary.to_string(index=False))
print('Selected experiment:',int(summary.val_accuracy.idxmax())+1)
