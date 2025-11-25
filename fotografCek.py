import cv2
import os
import time

# Yüz algılama için önceden eğitilmiş bir model yüklüyoruz
# Bu dosya, OpenCV kütüphanesi ile birlikte gelir
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Kaydedilecek klasör yolu
save_path = "./kisiler"

# Klasör yoksa oluştur
if not os.path.exists(save_path):
    os.makedirs(save_path)
    print(f"'{save_path}' klasörü oluşturuldu.")

# Video yakalama nesnesini oluştur. adını cap olarak belirledik.
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # DirectShow kullan (Windows için daha stabil)

# Kamera başlatılmasını bekle
if not cap.isOpened():
    print("Kamera açılamadı!")
    exit()

print("Program başlatıldı. 'q' tuşuna basarak çıkabilirsiniz.")

# Son fotoğraf çekim zamanı (yüz algılamada arka arkaya fotoğraf çekmemek için)
last_capture_time = 0
capture_delay = 2  # Saniye cinsinden bekleme süresi

while True:
    # Kameradan bir kare oku
    ret, frame = cap.read()

    # Kare doğru okunamazsa, kamerayı yeniden başlat
    if not ret or frame is None:
        print("Kamera okuma hatası, yeniden deneniyor...")
        cap.release() #kamera nesnesini serbest bırak
        time.sleep(0.5)
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        continue

    # Kareyi gri tonlamaya çevir (yüz algılama daha hızlı çalışır)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Gri tonlamalı karede yüzleri algıla -> Algoritma burada çalışır
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(30, 30)
        )

    """
    Algoritma açıklaması
    1. scaleFactor (varsayılan: 1.1)
    Görüntünün her ölçek adımında ne kadar küçültüleceğini belirler.
    Haar Cascade, yüzleri farklı boyutlarda algılamak için görüntüyü kademeli olarak küçültür. 
    Her adımda görüntü scaleFactor oranında küçülür.
    Düşük değerler (1.05): Daha hassas tarama, daha fazla yüz bulur ama daha yavaş
    Yüksek değerler (1.3+): Daha hızlı ama bazı yüzleri kaçırabilir
    Tavsiye edilen aralık: 1.05 - 1.4

    2. minNeighbors (varsayılan: 3)
    Bir tespitin geçerli sayılması için kaç komşu dikdörtgenin bulunması gerektiğini belirler.
    Cascade classifier aynı bölgede birden fazla tespit yapar. 
    Bu parametre, yanlış pozitifleri filtrelemek için minimum komşu sayısını ayarlar.
    Düşük değerler (1-3): Daha fazla tespit ama yanlış pozitifler artar
    Yüksek değerler (5-10): Daha az yanlış pozitif ama bazı gerçek yüzler kaçabilir

    3. minSize (varsayılan: None)
    Minimum algılanabilir nesne boyutu (genişlik, yükseklik) formatında.
    Kullanım: Küçük yüzleri veya uzaktaki nesneleri görmezden gelmek için.

    4. maxSize (varsayılan: None)
    Maximum algılanabilir nesne boyutu.
    Kullanım durumu: Çok yakın/büyük nesneleri filtrelemek için.

    """



    # Algılanan yüzleri dikdörtgen içine al. (x,y,x+genişlik,y+yüksekli)
    for (x, y, w, h) in faces:
        """
        Parametre	    Açıklama
        frame	        Dikdörtgenin çizileceği görüntü (video karesi)
        (x, y)	        Sol üst köşe noktası (başlangıç koordinatı)
        (x + w, y + h)	Sağ alt köşe noktası (bitiş koordinatı)
        (255, 0, 0)	    Renk BGR formatında: Mavi (Blue=255, Green=0, Red=0)
        2	            Çizgi kalınlığı (piksel cinsinden)
        """
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        
        # Yüz algılandığında ve belirli bir süre geçmişse fotoğraf çek
        current_time = time.time()
        if current_time - last_capture_time > capture_delay:
            # Dosya adını oluştur (zaman damgası ile)
            file_name = f"yuz_{int(current_time)}.jpg"
            full_path = os.path.join(save_path, file_name)
            
            # Fotoğrafı kaydet
            cv2.imwrite(full_path, frame)
            print(f"Yüz algılandı, fotoğraf çekildi ve '{full_path}' olarak kaydedildi.")
            last_capture_time = current_time

    # Görüntü penceresini göster
    cv2.imshow('Yuz Algilama', frame)

    # 'q' tuşuna basıldığında döngüden çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Yakalama nesnesini serbest bırak ve tüm pencereleri kapat
cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)  # Pencerelerin kapanması için ek bekleme

print("Program kapatıldı.")