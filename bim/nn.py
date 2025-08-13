import numpy as np
from keras import layers
from keras import Sequential
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Veriyi yükleme ve işleme
veri_seti = pd.read_csv('data_converted.csv')
y = veri_seti['Kapanis'].values
x = veri_seti.drop(columns=['Kapanis']).values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = Sequential()

model.add(layers.Dense(4,activation="relu"))
model.add(layers.Dense(4,activation="relu"))
model.add(layers.Dense(4,activation="relu"))
model.add(layers.Dense(4,activation="relu"))
model.add(layers.Dense(4,activation="relu"))
model.add(layers.Dense(4,activation="relu"))
model.add(layers.Dense(4,activation="relu"))
model.add(layers.Dense(1,activation="relu"))

model.compile(optimizer ="rmsprop",loss="mse")
model.fit(x_train,y_train,epochs=75,verbose=0)

modelin_kayibi = model.history.history["loss"]

plt.figure(figsize=(10,5))
plt.plot(np.arange(len(modelin_kayibi)),modelin_kayibi)
plt.title('Modelin Kaybı')
plt.xlabel('Eğitim İterasyonu')
plt.ylabel('Kayıp')

train_lose = model.evaluate(x_train,y_train)
train_lose = model.evaluate(x_test,y_test)

model_tahmini = model.predict(x_test)

karsilastirma = pd.DataFrame(y_test,columns=["Gerçek degerler"])
karsilastirma["Model Tahmini"] = model_tahmini
karsilastirma #gercek deger ile modelin karşılaştırılması
karsilastirma.describe()

plt.figure(figsize=(10,5))
plt.plot(karsilastirma["Gerçek degerler"],karsilastirma["Model Tahmini"],"o",label = "Gerçek Deger")
plt.plot(karsilastirma["Model Tahmini"],karsilastirma["Model Tahmini"],"--",label = "Model tahmini")
plt.title("Model tahmini ve Gerçek degerler arasındaki ilişki")
plt.legend()

from sklearn.metrics import mean_absolute_error,mean_squared_error

mae = mean_absolute_error(karsilastirma["Gerçek degerler"], karsilastirma["Model Tahmini"])
print("modelimizde +-",mae," hata mevcuttur")

veri_seti.describe().loc(axis=0)["mean"]["Kapanis"]

scalerr = MinMaxScaler()
scalerr.fit(x)

k = scalerr.transform(x)
dizi = model.predict(k)

veri_seti["model_tahmini"] = dizi

plt.figure(figsize=(14,6))
plt.plot(veri_seti["model_tahmini"],label = "gerçek degerler")
plt.plot(veri_seti["Kapanis"],label  ="Model tahmini")
plt.legend()

plt.figure(figsize=(14, 6))
plt.xlabel("Tarih")
plt.ylabel("Kapanış")
plt.title("Gerçek Deger Ve Makine ögrenmesi arasındaki Min-Max Farklara Göre Oluşabilecek Muhtemel Sapma")
x = veri_seti["Kapanis"]
diff = veri_seti["model_tahmini"] - veri_seti["Kapanis"]
y1 = x + diff.min()
y2 = x + diff.max()
plt.plot(veri_seti.index, x)
plt.fill_between(veri_seti.index, y1, y2, color='yellow', alpha=0.4,label ="Muhtemel sapma unsuru")
plt.legend()

from sklearn.metrics import confusion_matrix

# Öncelikle gerçek değerleri ve tahminleri sınıflandırmak için bir kriter belirleyelim.
# Burada basitçe, bir önceki günün kapanışına göre artış var mı yok mu sorusunu soracağız.
# Bu sebeple hem gerçek hem tahmin edilen değerlerin bir önceki güne göre farkını alıp
# artış(1) - azalış(0) şeklinde basit bir ikili sınıflandırma yapalım.

# Gerçek değerleri sınıflandırma:
y_test_class = []
for i in range(1, len(y_test)):
    if y_test[i] >= y_test[i-1]:
        y_test_class.append(1)
    else:
        y_test_class.append(0)

# Model tahminlerini sınıflandırma:
model_tahmini_class = []
model_tahmini = model_tahmini.flatten() # tahmin değerlerini düzleştir
for i in range(1, len(model_tahmini)):
    if model_tahmini[i] >= model_tahmini[i-1]:
        model_tahmini_class.append(1)
    else:
        model_tahmini_class.append(0)

# Uzunlukları eşitlemek adına bir önlem:
min_len = min(len(y_test_class), len(model_tahmini_class))
y_test_class = y_test_class[:min_len]
model_tahmini_class = model_tahmini_class[:min_len]

# Karmaşıklık matrisi oluştur
cm = confusion_matrix(y_test_class, model_tahmini_class)

print("Karmaşıklık Matrisi:")
print(cm)

# Optional: Confusion matrix'i görselleştirme
import seaborn as sns
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Azalış(0)", "Artış(1)"], yticklabels=["Azalış(0)", "Artış(1)"])
plt.xlabel("Model Tahmini")
plt.ylabel("Gerçek Durum")
plt.title("Karmaşıklık Matrisi")
plt.show()
