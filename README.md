# PyTorch Tabanlı Müzik Enstrümanı Sınıflandırma Projesi

Bu proje, Philharmonia veri kümesindeki ses kayıtlarından çıkarılan MFCC, CQT ve Mel spektrogramı özelliklerini kullanarak müzik enstrümanlarını sınıflandırmak için PyTorch tabanlı deneyler yürütür. ResNet mimarileri, iki adet artık bağlantı içermeyen temel modelle karşılaştırılabilir. Projede ayrıca kayıt düzeyinde veri bölme, istatistiksel karşılaştırma, grafik üretimi ve hesaplama maliyeti ölçümü araçları bulunur.

> Bu belge, ZIP arşivindeki Python dosyalarının ve `requirements.txt` dosyasının incelenmesiyle hazırlanmıştır. Veri kümesinin kendisi arşivde bulunmamaktadır.

## 1. Proje dosyaları

| Dosya | Açıklama |
|---|---|
| `feature_extraction.py` | Ses dosyalarını okur, 1 saniyelik parçalara ayırır ve MFCC, CQT, Mel özelliklerini çıkarır. |
| `splits.py` | Aynı kaynak kayıttan gelen parçaları aynı veri bölümünde tutan, sınıf bazında tabakalı kayıt düzeyinde bölme işlemini yapar. |
| `models.py` | ResNet-18/34/50/101/152, `plain_cnn` ve `vgg16` modellerini oluşturur. |
| `train.py` | Modelleri eğitir, test performansını değerlendirir ve sonuçları JSON/NPZ dosyalarına kaydeder. |
| `stats_analysis.py` | Tekrarlı deney sonuçları için tanımlayıcı istatistikleri, Friedman testini ve Holm düzeltmeli Wilcoxon testlerini üretir. |
| `plots.py` | Karmaşıklık matrisi, öğrenme eğrileri, sınıf bazlı metrikler ve performans-maliyet grafikleri oluşturur. |
| `complexity_benchmark.py` | Model parametrelerini, FLOPs/MACs değerlerini, bellek kullanımını, çıkarım hızını ve özellik çıkarım sürelerini ölçer. |
| `mel_scale_table.py` | HTK ve Slaney Mel ölçeklerini karşılaştıran CSV, LaTeX tablosu ve grafik üretir. |
| `count_the.py` | Makale dosyasında “the” kelimesinin kullanım sıklığını ve yoğun olduğu bölümleri raporlar. |
| `requirements.txt` | Projenin Python bağımlılıklarını listeler. PyTorch kurulumu ayrıca yapılır. |

## 2. Gereksinimler ve kurulum

Python ortamında `requirements.txt` içindeki paketler kurulmalıdır:

```bash
pip install -r requirements.txt
```

`requirements.txt`, PyTorch ve Torchvision paketlerini kurmaz. Bunlar kullanılacak işletim sistemi, Python sürümü ve CUDA sürümüne uygun şekilde ayrıca kurulmalıdır. Örneğin dosyada RTX 50 serisi ekran kartları için CUDA 12.8 tekerlek deposunu kullanan bir kurulum komutu önerilmiştir:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Kurulumdan sonra PyTorch'un CUDA aygıtını görüp görmediği kontrol edilebilir:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA kullanılamıyor')"
```

CUDA kullanılabilir değilse eğitim kodu CPU üzerinde çalışır. Kod, GPU bulunmadığında veya kurulu PyTorch derlemesi GPU'nun hesaplama mimarisini desteklemediğinde uyarı verir.

## 3. Veri kümesi klasör yapısı

`feature_extraction.py`, her enstrüman sınıfı için ayrı bir alt klasör bekler. Desteklenen uzantılar WAV, MP3, OGG, FLAC ve M4A'dır.

```text
dataset/
├── Cello/
│   ├── recording_01.wav
│   └── recording_02.mp3
├── Clarinet/
│   ├── recording_01.wav
│   └── recording_02.wav
└── ...
```

Sınıf adları alt klasör adlarından alfabetik sırayla oluşturulur. Bu nedenle sınıf etiketlerinin sırası, klasör adlarının alfabetik sırasına bağlıdır.

## 4. Özellik çıkarımı

Ses kayıtları 22.050 Hz örnekleme hızında, mono olarak yüklenir. Her kayıt örtüşmeyen 1 saniyelik parçalara ayrılır. Bir saniyeden kısa kayıtlar işleme alınmaz. Her parçanın kaynak kayıt kimliği (`groups`) saklanır; bu bilgi daha sonra kayıt düzeyinde veri bölmek ve veri sızıntısını önlemek için kullanılır.

Kullanılan temel parametreler:

| Parametre | Değer |
|---|---:|
| Örnekleme hızı | 22.050 Hz |
| Parça süresi | 1 saniye |
| Hop length | 512 |
| FFT boyutu | 2048 |
| Mel bant sayısı | 128 |
| MFCC katsayısı | 32 |
| CQT bin sayısı | 84 |
| CQT bins per octave | 12 |
| CQT minimum frekansı | C1 |
| Mel ölçeği | Slaney (`htk=False`) |

Özelliklerin doğal boyutları:

| Özellik | Boyut |
|---|---:|
| MFCC | 32 × 44 |
| CQT | 84 × 44 |
| Mel spektrogramı | 128 × 44 |

Özellikleri çıkarmak için:

```bash
python feature_extraction.py --data_dir "dataset" --out_dir "features"
```

Yalnızca belirli özellikleri çıkarmak için:

```bash
python feature_extraction.py --data_dir "dataset" --out_dir "features" --features mfcc mel
```

Çıktı klasöründe her özellik için sıkıştırılmış NPZ dosyası ve veri kümesi istatistiklerini içeren `dataset_stats.json` dosyası oluşturulur. NPZ dosyaları özellik dizisini (`X`), sınıf etiketlerini (`y`), kaynak kayıt kimliklerini (`groups`), parça indekslerini, sınıf adlarını ve kaynak dosya adlarını içerir.

## 5. Veri bölme ve veri sızıntısının önlenmesi

Bölme işlemi segment düzeyinde değil, kaynak kayıt düzeyinde gerçekleştirilir. Aynı ses kaydından elde edilen bütün 1 saniyelik parçalar yalnızca eğitim, doğrulama veya test kümelerinden birine atanır. Böylece aynı kaydın parçalarının hem eğitim hem test kümelerinde bulunması engellenir.

Varsayılan oranlar yaklaşık olarak:

- Eğitim: %70
- Doğrulama: %10
- Test: %20

Oranlar kaynak dosyalar üzerinden, her sınıf için ayrı ayrı uygulanır. Doğrulama kümesi erken durdurma ve öğrenme oranı azaltma işlemlerinde kullanılır. Test kümesi eğitim sırasında kullanılmaz; son performans değerlendirmesi için ayrılır.

## 6. Modeller

`models.py` aşağıdaki mimarileri destekler:

- ResNet-18
- ResNet-34
- ResNet-50
- ResNet-101
- ResNet-152
- `plain_cnn`
- `vgg16` (Batch Normalization içeren VGG16)

Bütün modeller sıfırdan eğitilir. ResNet ve VGG16 için önceden eğitilmiş ImageNet ağırlıkları kullanılmaz. Giriş özellik haritası tek kanallıdır ve modelin başındaki `Expand3` katmanı ile üç kanala genişletilir. Bu işlem bellekte üç ayrı kopya oluşturmak yerine tensör görünümü (`expand`) kullanır.

## 7. Model eğitimi ve değerlendirme

Eğitim betiğinin varsayılan ayarları:

| Ayar | Varsayılan |
|---|---:|
| Tekrar sayısı (`runs`) | 20 |
| En fazla epoch | 100 |
| Batch size | 64 |
| Öğrenme oranı | 0.001 |
| Optimizer | Adam |
| Kayıp fonksiyonu | Cross-entropy |
| ReduceLROnPlateau faktörü | 0.1 |
| ReduceLROnPlateau sabrı | 5 epoch |
| Early stopping sabrı | 10 epoch |
| Test oranı | 0.20 |
| Doğrulama oranı | 0.10 |

Normalizasyon ortalaması yalnızca ilgili deneyin eğitim bölümünden hesaplanır. Her tekrarın tohumu veri bölme işlemini, ağırlıkların başlangıç değerlerini ve mini-batch sırasını belirler. Aynı tohum, farklı model ve özellik karşılaştırmalarında aynı kayıt düzeyindeki bölmeyi sağlar.

Üç özellik ve beş ResNet derinliğiyle varsayılan deney:

```bash
python train.py --features mfcc cqt mel --depths 18 34 50 101 152 --runs 20
```

Daha kısa bir deneme için:

```bash
python train.py --features mel --depths 18 50 --runs 5
```

Artık bağlantı içermeyen temel modelleri de eklemek için:

```bash
python train.py --features mel --depths 18 50 --baselines plain_cnn vgg16 --runs 5
```

Üç özellik haritasını aynı çözünürlüğe getirmek için örnek:

```bash
python train.py --features mfcc cqt mel --resize 64 44 --out results_64x44.json
```

Başlıca çıktı dosyaları:

- `results.json`: Model ve özellik kombinasyonlarının deney sonuçları.
- `results_config.json`: Kullanılan parametreler, yazılım sürümleri, cihaz ve deney protokolü.
- `preds/`: Her kombinasyon ve tohum için gerçek etiketleri, tahminleri ve olasılıkları içeren NPZ dosyaları.

Sonuçlarda doğruluk (accuracy), macro-F1, weighted-F1 ve one-vs-rest macro-AUC hesaplanır. Ayrıca sınıf bazında precision, recall, F1 ve destek sayısı; eğitim süresi, epoch başına süre, çıkarım gecikmesi ve GPU bellek kullanımı kaydedilir. Tek etiketli çok sınıflı sınıflandırmada micro-F1 doğruluğa eşit olduğundan kodda ayrıca raporlanmaz.

## 8. İstatistiksel analiz

`stats_analysis.py`, tekrarlar üzerinden ortalama, standart sapma ve %95 t güven aralığını hesaplar. Aynı tohumların eşleştirilmiş deney sonuçları kullanılarak:

1. Her özellik için modeller arasında Friedman testi,
2. Her model için özellikler arasında Friedman testi,
3. İkili karşılaştırmalar için Wilcoxon işaretli sıralar testi,
4. Çoklu karşılaştırmalar için Holm düzeltmesi

uygulanır. Ayrıca eğitim ve doğrulama doğruluğu arasındaki fark raporlanır.

Kullanım:

```bash
python stats_analysis.py --results results.json --metric accuracy --out_dir stats
```

Birden fazla sonuç dosyası birlikte analiz edilebilir:

```bash
python stats_analysis.py --results results_mfcc.json results_cqt.json results_mel.json --metric macro_f1 --out_dir stats
```

Desteklenen metrikler: `accuracy`, `macro_f1`, `weighted_f1` ve `mean_auc`.

Oluşturulan CSV dosyaları:

- `descriptive.csv`
- `friedman.csv`
- `pairwise_wilcoxon_holm.csv`
- `train_val_accuracy_gap.csv`
- `performance_vs_cost.csv`

## 9. Grafikler ve sınıf bazlı sonuçlar

`plots.py`, kaydedilmiş test tahminlerini kullanarak karmaşıklık matrisi üretir. Böylece karmaşıklık matrisi, ilgili deneyin kaydedilmiş tahminleriyle oluşturulur. Ayrıca öğrenme eğrileri, sınıf bazında precision/recall/F1 tablosu ve doğruluk-maliyet grafiği oluşturulur.

```bash
python plots.py --results results.json --feature_dir features --preds_dir preds --out_dir figures
```

Belirli bir model-özellik kombinasyonu ve tohum için:

```bash
python plots.py --results results.json --feature_dir features --preds_dir preds --out_dir figures --key mel_resnet50 --seed 0
```

Varsayılan olarak en yüksek ortalama doğruluğa sahip kombinasyon seçilir. Çıktılar `figures/` klasörüne yazılır. `features/dataset_stats.json` mevcutsa sınıf başına kaynak dosya ve segment sayısı grafiği de oluşturulur.

## 10. Hesaplama maliyeti ve karmaşıklık ölçümü

`complexity_benchmark.py` iki tür ölçüm yapar:

**Model maliyeti:** Eğitilebilir parametre sayısı, buffer sayısı, ileri geçiş FLOPs/MACs, tek örnek çıkarım gecikmesi, batch-64 throughput ve batch-64 eğitim adımındaki tepe GPU belleği.

**Özellik çıkarım maliyeti:** MFCC, CQT ve Mel çıkarım süreleri 1, 2, 4, 8, 16 ve 32 saniyelik sinyaller için ölçülür. Süre ile sinyal uzunluğu arasındaki ilişki log-log doğrusal uyumla yaklaşık olarak modellenir.

Çalıştırma:

```bash
python complexity_benchmark.py --out_dir complexity
```

Yalnızca özellik çıkarım maliyetini ölçmek, model ölçümlerini atlamak için:

```bash
python complexity_benchmark.py --out_dir complexity --skip_models
```

Oluşturulan temel CSV dosyaları:

- `model_costs.csv`
- `feature_time_vs_duration.csv`
- `feature_time_loglog_fit.csv`

GPU bellek ölçümü CUDA gerektirir. FLOPs ölçümü kullanılan PyTorch sürümüne bağlı olarak elde edilemeyebilir; betik bu durumda uyarı verir.

## 11. Mel ölçeği tablosu ve grafiği

`mel_scale_table.py`, HTK Mel formülü ile Librosa'nın varsayılan Slaney Mel ölçeğini karşılaştırır. Betik çalıştırıldığı geçerli çalışma klasörüne şu dosyaları yazar:

- `mel_scale_table.csv`
- `mel_scale_table.tex`
- `mel_scale.png`

Çalıştırma:

```bash
python mel_scale_table.py
```

Kodda `MEL_HTK = False` olduğu için MFCC ve Mel çıkarımında Librosa'nın Slaney ölçeği kullanılır. HTK formülü karşılaştırma tablosunda ayrıca gösterilir.

## 12. Makaledeki “the” kelimesini sayma

`count_the.py`, TXT, DOCX veya PDF makale dosyasında “the” kelimesini sayar. Son “References” başlığından sonraki kaynakça bölümü analiz dışında bırakılır.

```bash
python count_the.py manuscript.pdf
```

En yoğun  paragraf sayısını ve cümle eşiğini değiştirmek için:

```bash
python count_the.py manuscript.docx --top 20 --min_per_sentence 3
```

PDF ve DOCX okumak için sırasıyla `pypdf` ve `python-docx` paketleri gerekir; bu paketler `requirements.txt` içinde listelenmiştir.

## 13. Önerilen uçtan uca çalışma sırası

Projenin temel deney akışı aşağıdaki sırayla yürütülür:

```text
Ses veri kümesi
      |
      v
feature_extraction.py
      |
      +---- MFCC NPZ
      +---- CQT NPZ
      +---- Mel NPZ
      |
      v
train.py  <---- splits.py
      |
      +---- results.json
      +---- preds/*.npz
      +---- results_config.json
      |
      +------------------------+
      |                        |
      v                        v
stats_analysis.py           plots.py
      |                        |
      v                        v
stats/*.csv                 figures/*
      |
      +------------------------+
      |
      v
complexity_benchmark.py
      |
      v
complexity/*.csv
```

Önce özellikler çıkarılır, ardından eğitim ve test değerlendirmesi yapılır. Eğitim sonuçları elde edildikten sonra istatistiksel analiz ve grafik üretimi çalıştırılır. Hesaplama maliyeti ölçümü ise ayrı bir betik olarak yürütülebilir.

## 14. Önemli uygulama notları

- Veri kümesi ZIP arşivinin içinde değildir; `--data_dir` ile veri kümesinin bulunduğu klasör gösterilmelidir.
- Özellik çıkarımı ve eğitim aşamalarında kullanılan klasör yollarının aynı çalışma dizinine göre doğru olduğundan emin olunmalıdır.
- `train.py`, aynı çıktı JSON dosyası mevcutsa tamamlanmış konfigürasyonları atlayarak kaldığı yerden devam eder. Yeni ve bağımsız bir deney için farklı bir `--out` dosya adı ve uygun bir `--preds_dir` kullanılması önerilir.
- `--runs` değerinin artırılması istatistiksel özetlerin daha fazla tekrar üzerinden hesaplanmasını sağlar; çalışma süresini de artırır.
- Sınıf başına kaynak kayıt sayısı çok azsa, kayıt düzeyinde bölme nedeniyle bazı sınıflarda doğrulama örneği bulunmayabilir. Veri kümesinin sınıf başına kayıt dağılımı deney öncesinde kontrol edilmelidir.
- Kodda GPU bellek ölçümü CPU üzerinde `NaN` olarak kaydedilir.
- `mel_scale_table.py` ve `count_the.py` çıktılarını, komutun çalıştırıldığı dizinde oluşturur.
- Sonuçların yeniden üretilebilirliği için `results_config.json` dosyasının, sonuç JSON'u ve tahmin dosyalarıyla birlikte saklanması yararlıdır.

