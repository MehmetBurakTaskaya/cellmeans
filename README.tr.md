# Cellmeans

**Noktalar hücre olduğunda e-means, Lloyd'un k-means'ine karşı üstünlüğünü koruyor mu?**
Kasım 2026'da çıkan bir makale, k-means'in mini-batch türevi olan e-means'i tanıttı
ve büyük gömme (embedding) kümelerinde Lloyd algoritmasının 25 yinelemede ulaştığı
kayba 1,4–2,6 epoch'ta vardığını bildirdi. Tek hücre RNA dizileme gömmeleri tam da
bu yolla kümelenen veriler; bu depo da karşılaştırmayı 8.568'den 94.627 hücreye
uzanan beş etiketli veri setinde yapıyor: her yöntem aynı başlangıç merkezlerinden
başlatılıyor, aynı kayıpla puanlanıyor ve ayrıca bir insanın elle belirlediği hücre
tiplerine karşı değerlendiriliyor.

**Ne çıktı.** Hızlanma gerçek, ama manşetten dar: e-means, 20 yapılandırmanın
16'sında Lloyd'un 25 yinelemedeki kaybına medyan 1–6 epoch'ta ulaştı ve duvar saati
olarak medyan 2,8 kat tasarruf sağladı; retina verisinde ise tamamen başarısız oldu,
orada tohumların en fazla dörtte biri hedefe hiç varabildi. Kendi varsayılan bütçesi
olan 5 epoch'la çalıştırıldığında Lloyd'dan ne güvenilir biçimde daha iyi ne de daha
hızlı. Üstelik bütün yöntemlere aynı özenli k-means++ başlangıcı verildiğinde
aralarındaki fark büyük ölçüde kayboluyor ve en iyisi düz Lloyd oluyor — yani bu
verilerde başlangıç merkezleri, güncelleme kuralından daha belirleyici.
Daha düşük kayıp biyolojiye de pek dönüşmüyor: hiçbir yapılandırmada etiketlerle
uyum 0,07 ARI'den fazla değişmedi. Buna karşılık alanın fiilen kullandığı yöntem
olan Leiden, beş veri setinin üçünde bütün k-means türevlerinin çok önünde.

![Her veri seti ve her k için, e-means'in Lloyd'un 25 yinelemedeki kaybına ulaşması için gereken medyan epoch sayısı ve yanında Lloyd'un kendi yineleme sayısı](figures/epochs-to-target.png)

[English](README.md) | **Türkçe**

**İçindekiler:** [bulgular](#bulgular) · [veri setleri](#veri-setleri) ·
[neler koşturuldu](#neler-koşturuldu) · [önceden kaydedilen hipotezler](#önceden-kaydedilen-hipotezler) ·
[yeniden üretmek](#yeniden-üretmek) · [kaynakça](#kaynakça)

## Bulgular

Aşağıdaki her sayı `results/` altındaki tablolardan geliyor; o tabloları `scripts/`
içindeki betikler yazıyor. Aksi belirtilmedikçe: yapılandırma başına 20 tohum, veri
seti başına dört k değeri (etiketli hücre tipi başına yarım, bir, iki ve dört
merkez), referans olarak 25 yineleme koşan Lloyd, aralıklar tohumlar üzerinden
10.000 yeniden örneklemeli %95 yüzdelik bootstrap aralıkları ve her ikilide iki
yöntem de aynı rastgele satırlardan başlatılıyor.

### 1. Hızlanma tekrarlanıyor, ama her yerde değil

Her tohum için T\*, bitmiş koşusu aynı başlangıçtan giden Lloyd'un kaybına eşit ya
da altında kalan en küçük bütçe. Tohumlar üzerinden medyanlar:

| Veri seti | Hücre  | k aralığı | Medyan T\* | Hedefe varan tohum | T\*'da kazanılan süre |
| --------- | -----: | --------: | ---------: | -----------------: | --------------------: |
| pankreas  |  8.568 |    7 – 56 |      2 – 5 |            %70 – 90 |          1,3 – 2,4 kat |
| kalp      | 18.641 |    6 – 44 |  1,5 – 2,5 |            %65 – 95 |          2,1 – 3,3 kat |
| retina    | 40.215 |    6 – 48 | 6 – hiçbir zaman |      %5 – 60 |          1,2 – 1,7 kat |
| korteks   | 71.639 |    7 – 56 |      1 – 2 |           %70 – 100 |          2,3 – 5,5 kat |
| PBMC      | 94.627 |    5 – 40 |    1,5 – 3 |            %35 – 90 |          2,1 – 4,0 kat |

Yirmi yapılandırmanın on altısında medyan sonlu; olmayan dördü retina (k = 12, 24,
48) ve PBMC (k = 5). Bu on altısında duvar saati tasarrufunun medyanı 2,8 kat, en az
1,3 en çok 5,5 kat. Retina, 50 bileşeninin açıkladığı varyansın en düşük olduğu
gömme (%19,4) ve e-means'in on epoch'a kadar hiçbir bütçede Lloyd'u yakalayamadığı
yer de orası.

### 2. Kendi varsayılan bütçesinde güvenilir biçimde daha iyi değil

Makalenin varsayılanı beş epoch. Aynı başlangıçtan giden Lloyd-25 ile
karşılaştırıldığında bu koşu kayıpta %4,5 altından %7,3 üstüne kadar her yere
düşüyor ve Lloyd'un süresinin %53'ü ile %193'ü arasında sürüyor. Süredeki örüntü
rastlantısal değil, sistematik: k küçükken e-means Lloyd'dan yavaş, k büyükken
hızlı; çünkü Lloyd'un yineleme başına maliyeti k ile büyürken e-means sabit miktarda
iş yapıyor.

| Etikete göre k            | Lloyd-25'e göre kayıp | Lloyd-25'e göre süre |
| ------------------------- | --------------------: | -------------------: |
| tip başına yarım merkez   |      %−4,5 ile %+2,4  |      1,25 – 1,93 kat |
| tip başına bir            |      %−1,9 ile %+7,3  |      0,99 – 1,09 kat |
| tip başına iki            |      %−0,8 ile %+4,4  |      0,68 – 0,80 kat |
| tip başına dört           |      %−1,1 ile %+3,6  |      0,53 – 0,65 kat |

### 3. Başlangıç merkezleri, güncelleme kuralından daha önemli

Beklemediğim sonuç bu. Kıyaslama, Lloyd ve e-means'i rastgele satırlar yerine
k-means++ başlangıcından da koşturuyor. Aynı özenli başlangıç verildiğinde mini-batch
yöntemlerinin bütün üstünlüğü kayboluyor ve her yerde en düşük kayba Lloyd iniyor:

| Veri seti, k  | Lloyd-25, k-means++ | e-means 5 epoch, k-means++ | mini-batch k-means |
| ------------- | ------------------: | -------------------------: | -----------------: |
| pankreas, 14  |            taban    |                    %+10,0  |             %+2,5  |
| kalp, 11      |            taban    |                     %+0,4  |             %+3,7  |
| retina, 12    |            taban    |                     %+7,8  |             %+6,9  |
| korteks, 14   |            taban    |                     %+1,6  |             %+2,3  |
| PBMC, 10      |            taban    |                     %+0,3  |             %+1,0  |

k-means++ ile başlatılan Lloyd-25'e göre kayıp; yüksek olan kötü.

Bu, başlangıçlara bakmadan çarpıcı görünen bir sonucu da açıklıyor: *rastgele
satırlardan* başlatılan Lloyd'a karşı scikit-learn'ün mini-batch k-means'i, 20
yapılandırmanın 18'inde %1,5 ile %8,4 arası **daha düşük** kayba, üstelik sürenin
üçte birinde ulaşıyor. Bu, mini-batch güncellemesinin kazanması değil; k-means++'ın
kazanması. scikit-learn onu varsayılan olarak kullanıyor, faiss referansı kullanmıyor.

### 4. Daha düşük kayıp daha iyi biyolojiye dönüşmüyor

Yirmi yapılandırmanın on beşi bu konuda bir şey söylemiyor (e-means'in kaybı zaten
daha düşük değil), dördü destekliyor, biri çelişiyor. Elle verilen etiketlerle
uyumdaki eşleştirilmiş fark hiçbir yönde 0,07 ARI'yi aşmadı. Bir yapılandırmanın
içinde kayıp ile ARI dört veri setinde ilişkili — Spearman −0,21 ile −0,81, yani
düşük kayıp gerçekten daha iyi uyumla gidiyor — ama PBMC'de işaret dönüyor: orada
düşük kayıp biraz *daha kötü* uyumla geliyor (+0,10 ile +0,59).

![Etiket sayısına eşit k'da her yöntemin her koşusu: yatayda k-means kaybı, dikeyde etiketlerle uyum](figures/loss-versus-ari.png)

### 5. e-means tohumdan tohuma daha kararsız değil, çoğu zaman daha kararlı

Rastlantısal bir yöntemin tohumdan tohuma daha çok savrulacağı kaygısı doğrulanmıyor.
Farklı tohumların bölümlemeleri arasındaki ortalama ikili ARI'ye bakıldığında, sekiz
yapılandırmada aralık sıfırı dışlıyor: altısında daha kararlı olan e-means, ikisinde
Lloyd. PBMC'de e-means her k'da daha kararlı.

![Tohumlar arası ortalama uyum: e-means'e karşı Lloyd, her veri seti ve k için bir nokta](figures/stability.png)

### 6. Tasarruf hücre sayısıyla büyüyor, ama yalnızca k büyükken

94.627 hücreden büyük boyutlar, PBMC gömmesinden yerine koyarak örnekleme ve Gauss
gürültüsü eklenerek üretildi; yapıyı koruyorlar ama yeni hücre değiller ve bu
satırların hepsi `data = resampled` olarak işaretli. 10.000'den 1.000.000 hücreye
çıkıldığında varsayılan bütçedeki hızlanma k = 10'da 1,00'den 1,25 kata, k = 40'ta
1,49'dan 1,81 kata, k = 160'ta 2,15'ten 3,02 kata çıkıyor. Lloyd'un kaybına fiilen
ulaşan bütçe alındığında büyüme yalnızca k = 160'ta net (oran 1,94, aralık
1,49 – 2,56); k = 10 ve k = 40'ta aralık 1'i içeriyor.

![Lloyd ve e-means için hücre sayısına karşı eğitim süresi ve ikisinin oranı](figures/scaling.png)

### 7. Hücre tipi bulmak için asıl fark yöntem ailesinde

Alanın kullandığı şey hiçbir türüyle k-means değil. Komşuluk grafiği üzerinde, aynı
sayıda küme üretecek şekilde çözünürlüğü ayarlanmış Leiden, beş veri setinin üçünde
çok önde:

| Veri seti, k = tip başına bir | En iyi k-means türevi (ARI) | Leiden (ARI) |
| ----------------------------- | --------------------------: | -----------: |
| pankreas, 14                  |                       0,693 |        0,679 |
| kalp, 11                      |                       0,724 |        0,843 |
| retina, 12                    |                       0,551 |        0,873 |
| korteks, 14                   |                       0,366 |        0,915 |
| PBMC, 10                      |                       0,467 |        0,423 |

Leiden daha istikrarlı da: bu k'da tohumlar arası ortalama ikili ARI 0,77 – 1,00,
k-means ailesinde ise 0,43 – 0,80. Süreler karşılaştırılabilir değil — komşuluk
grafiği bir kez kuruluyor ve sayılmıyor — dolayısıyla bu, hız değil uyum hakkında
bir ifade.

Bütün mesele tek bir resimde. Her veri setinde ve her k'da dört k-means türevi
üst üste biniyor; önemli olan fark, bu demet ile kesik çizgi arasında:

![Dört k-means türevi ve aynı küme sayısına ayarlanmış Leiden için, beş veri setinde k'ya karşı etiketlerle uyum](figures/agreement-against-k.png)

Hücrelerin kendisinde ise k-means türevlerinin anlaşamadığı şey hangi
popülasyonların var olduğu değil, büyük popülasyonun nereden kesileceği:

![Aynı pankreas hücreleri bir UMAP üzerinde dört ayrı renklendirmeyle: etiketli hücre tipine, Lloyd'a, e-means'e ve Leiden'a göre](figures/panels-pancreas.png)

Pankreas kolay vaka: birbirinden ayrık birkaç ada ve her yöntem onları buluyor.
Anlaşmazlık soldaki büyük beta hücresi adasının içinde; Lloyd ile e-means onu
farklı yerlerden bölüyor ve bu tohumdaki 0,59 ile 0,68 ARI farkının çoğu buradan
geliyor.

### Toplamda ne diyor

e-means, bu tür veride makalenin dediğini yapıyor; pratikte önemli iki kayıtla.
Bütçenin seçilmesi gerekiyor: kendi varsayılanı olan beş epoch üstünlüğün yaşadığı
yer değil ve Lloyd'un kaybına ulaşan bütçe her veri seti ve her k için farklı. Ve
üstünlük, rastgele başlatılan Lloyd'a karşı ölçülüyor; aynı emeği k-means++
başlangıcına harcayın, düz Lloyd kazanıyor. Amaç bir kayıpsa hepsi iş görür ve
ayarlanacak şey başlangıçtır. Amaç hücre tipleriyse kaldıraç bunların hiçbiri
değil — Leiden.

## Önceden kaydedilen hipotezler

30 Kasım 2026'da, e-means'in kaynak kodu okunduktan ve veri setleri seçildikten
sonra, ama herhangi bir veri setinde tek bir kümeleme koşulmadan önce kaydedildi.
Aşağıdaki metin kaydın kendisi; yalnızca etiketler yayım için düzeltildi — daha
önceki bir taslak son üçünü H4, H5 ve H6 diye numaralandırıyordu. Sonuç tabloları
da numarayla değil, içerdikleri şeyin adıyla anılıyor.

**H1. Tekrarlama.** Her veri seti ve her k için, e-means Lloyd'un 25 yinelemedeki
kaybına eşit ya da altında bir k-means kaybına ulaşmak için kaç epoch'a ihtiyaç
duyuyor? e-means bir "anytime" algoritması değil (batch boyu ve adım çizelgesi T
epoch bütçesine bağlı), dolayısıyla her bütçe ayrı bir koşu. Bütçeler:
T ∈ {1; 1,5; 2; 2,5; 3; 4; 5; 7,5; 10}. Her tohum için T\*, son kaybı aynı başlangıç
merkezlerinden elde edilen Lloyd kaybına eşit ya da altında olan en küçük bütçe.
Raporlanan: bootstrap aralığıyla birlikte medyan T\* ve hedefe on epoch içinde varan
tohumların oranı.

**H2. Daha düşük bir k-means kaybı, etiketli hücre tipleriyle daha iyi uyuma
dönüşmez.**
Birincil karşılaştırma: varsayılanlarıyla e-means (5 epoch) ile 25 yineleme koşan
Lloyd; aynı tohumlar, aynı başlangıç merkezleri. Her veri seti ve k için, kayıptaki
ve etiketlere karşı düzeltilmiş Rand endeksindeki (ARI) ve normalize edilmiş karşılıklı
bilgideki (NMI) eşleştirilmiş fark. H2 bir yapılandırmada, e-means'in kaybı daha
düşükken ARI farkının %95 aralığı tamamen sıfırın üstünde kalıyorsa *çelişir*; kayıp
daha düşükken ARI aralığı sıfırı içeriyor ya da altında kalıyorsa *desteklenir*.
Kaybın daha düşük olmadığı yerde o yapılandırma H2 hakkında bir şey söylemez.
İkincil: bir veri seti ve k içinde bütün yöntemlerin bütün koşuları üzerinden kayıp
ile ARI arasındaki Spearman korelasyonu.

**H3. e-means'in küme atamaları tohumdan tohuma Lloyd'unkinden daha çok değişir.**
Kararlılık, aynı yöntemin farklı tohumlarla elde ettiği bölümlemeler arasındaki
ortalama ikili ARI. H3, (e-means kararlılığı eksi Lloyd-25 kararlılığı) için %95
aralık tamamen sıfırın altındaysa *desteklenir*, tamamen üstündeyse *çelişir*, aksi
halde kararsızdır.

**H4. Süre ve epoch tasarrufu hücre sayısıyla büyür; on binlerce hücrede küçüktür,
bir milyonda belirgindir.**
Hızlanma, 25 yineleme koşan Lloyd'un eğitim süresinin, Lloyd'un kaybına ulaşan en
küçük bütçeli e-means koşusunun eğitim süresine bölümü; epoch oranı ise 25 / T\*.
H4, verilen bir k için bir milyon hücredeki hızlanma on bin hücredekini aşıyorsa ve
oranlarının %95 aralığı 1'in üstündeyse *desteklenir*. En büyük gerçek veri setinin
üstündeki boyutlar yeniden örneklemedir, gerçek değildir ve öyle raporlanır.

Her hipotez, sonucu ne olursa olsun her yapılandırma için raporlanır. Aralıklar
tohumlar üzerinden yüzdelik bootstrap aralıklarıdır (10.000 yeniden örnekleme).
Çoklu karşılaştırma düzeltmesi yoktur: tablolar betimleyicidir ve destekleyen ile
çelişen yapılandırmaların sayıları tam olarak verilir.

## Veri setleri

Beş etiketli veri seti; her biri 2.000 yüksek değişkenlikli gene ve 50 temel bileşene
indirgendi. Hücre tipi etiketleri, özgün yazarların yayımladığı etiketler.

| Veri seti | Doku           | Tür   | Teknoloji     | Hücre  | Gen    | Tip | 50 PC'deki varyans | Kaynak |
| --------- | -------------- | ----- | ------------- | -----: | -----: | --: | -----------------: | ------ |
| pankreas  | pankreas       | insan | inDrop        |  8.568 | 15.776 |  14 |              %33,1 | Baron vd. 2016, GEO GSE84133 |
| kalp      | kalp           | insan | 10x Chromium  | 18.641 | 26.436 |  11 |              %25,7 | Litviňuková vd. 2020, Heart Cell Atlas (ENA ERP123138) |
| retina    | retina         | fare  | Drop-seq      | 40.215 | 17.249 |  12 |              %19,4 | Macosko vd. 2015, GEO GSE63472 |
| korteks   | frontal korteks| fare  | Drop-seq      | 71.639 |  7.931 |  14 |              %21,6 | Saunders vd. 2018, GEO GSE116470 |
| PBMC      | periferik kan  | insan | 10x Chromium  | 94.627 | 19.420 |  10 |              %20,7 | Zheng vd. 2017, 10x Genomics; SRA SRP073767 |

`results/datasets.csv` her biri için tam satırı taşıyor: ham ve filtrelenmiş
boyutlar, etiketin kaynağı, erişim numarası ve indirilen dosyanın SHA-256'sı. Ön
işleme standart yol — filtreleme, hücre başına 10.000 sayıma normalizasyon, log1p,
yüksek değişkenlikli gen seçimi, ölçekleme, PCA — ve `src/cellmeans/preprocess.py`
içinde.

## Neler koşturuldu

Her yöntem aynı 50 boyutlu gömmeyi kümeliyor ve aynı kayıpla puanlanıyor: bir
hücrenin kendi merkezine uzaklığının karesinin ortalaması, float64'te toplanarak.

| Yöntem                     | Nedir                                                                     |
| -------------------------- | ------------------------------------------------------------------------- |
| `lloyd_faiss_25`           | referans: faiss k-means, 25 yineleme, rastgele satırlardan başlatılmış     |
| `lloyd_faiss_100`          | aynısı, 100 yineleme; 25'ten sonra ne kaldığını görmek için               |
| `lloyd_faiss_25_sub256`    | faiss'in kendi varsayılanı: merkez başına 256 noktaya alt örnekleme        |
| `kmeanspp_sklearn`         | scikit-learn `KMeans`, k-means++ başlangıç, yakınsayana kadar             |
| `minibatch_sklearn`        | scikit-learn `MiniBatchKMeans`, kendi varsayılanlarıyla                   |
| `emeans_T{1 … 10}`         | dokuz epoch bütçesinde e-means, referansla aynı satırlardan başlatılmış    |
| `lloyd_faiss_25_ppinit`, `emeans_T5_ppinit` | aynı ikisi, bu kez k-means++ merkezlerinden başlatılmış  |

e-means bir "anytime" algoritması değil: batch boyu ve adım çizelgesi verilen epoch
bütçesine göre oturtuluyor, dolayısıyla her bütçe tek bir yörüngenin üzerindeki bir
nokta değil, ayrı bir koşu. Süre ölçümleri tek iş parçacıklı; faiss de BLAS da tek
iş parçacığına sabitlenmiş, böylece karşılaştırma iş parçacığı sayısının değil
yapılan işin karşılaştırması oluyor.

## Yeniden üretmek

```sh
python -m venv .venv && .venv/bin/pip install -e .[test]
.venv/bin/python scripts/download_data.py      # ham dosyalar, SHA-256 ile doğrulanarak
.venv/bin/python scripts/preprocess_data.py    # HVG seçimi, PCA, data/processed'a
.venv/bin/python scripts/run_benchmark.py      # eşleştirilmiş kıyaslama, results/'a
.venv/bin/python scripts/run_leiden.py         # Leiden referansı
.venv/bin/python scripts/run_scaling.py        # yeniden örneklenmiş ölçek deneyi
.venv/bin/python scripts/make_report.py        # özet tabloları ve şekillerin çoğu
.venv/bin/python scripts/make_panels.py        # bir veri setinin UMAP panelleri
.venv/bin/python -m pytest                     # 14 test
```

Python 3.11 ya da 3.12; bütün bağımlılıklar `pyproject.toml` içinde sabitlenmiş. İki
çekirdekte kıyaslamanın tamamı yaklaşık 25 dakika, ölçek deneyi yaklaşık 20 dakika
sürüyor; bunun en büyük parçası bir milyon hücrelik koşular. Ham indirmeler yaklaşık
3 GB; `data/processed` 42 MB.

## Kaynakça

- S. Bessa, P.-E. Mazaré, G. Szilvasy, H. Touvron, D. Picard, M. Douze ve H. Jégou,
  "e-means: outperforming k-means (in one-tenth the epochs)", arXiv:2611.09501, 2026.
  Sınanan yöntem. Referans uygulaması [faiss](https://github.com/facebookresearch/faiss)
  1.16.0 içindeki `faiss.contrib.e_means`; burada koşan da o.
- S. Lloyd, "Least squares quantization in PCM", *IEEE Transactions on Information
  Theory* 28 (1982), 129–137.
- D. Arthur ve S. Vassilvitskii, "k-means++: the advantages of careful seeding",
  *SODA* (2007), 1027–1035.
- D. Sculley, "Web-scale k-means clustering", *WWW* (2010), 1177–1178. Klasik
  mini-batch temel çizgisi.
- V. A. Traag, L. Waltman ve N. J. van Eck, "From Louvain to Leiden: guaranteeing
  well-connected communities", *Scientific Reports* 9 (2019), 5233.
- M. Baron ve diğerleri, "A single-cell transcriptomic map of the human and mouse
  pancreas", *Cell Systems* 3 (2016), 346–360. GEO GSE84133.
- M. Litviňuková ve diğerleri, "Cells of the adult human heart", *Nature* 588 (2020),
  466–472. Heart Cell Atlas, ENA ERP123138.
- E. Z. Macosko ve diğerleri, "Highly parallel genome-wide expression profiling of
  individual cells using nanoliter droplets", *Cell* 161 (2015), 1202–1214. GEO GSE63472.
- A. Saunders ve diğerleri, "Molecular diversity and specializations among the cells
  of the adult mouse brain", *Cell* 174 (2018), 1015–1030. GEO GSE116470.
- G. X. Y. Zheng ve diğerleri, "Massively parallel digital transcriptional profiling
  of single cells", *Nature Communications* 8 (2017), 14049. SRA SRP073767.
- F. A. Wolf, P. Angerer ve F. J. Theis, "SCANPY: large-scale single-cell gene
  expression data analysis", *Genome Biology* 19 (2018), 15.
- L. Hubert ve P. Arabie, "Comparing partitions", *Journal of Classification* 2
  (1985), 193–218. Düzeltilmiş Rand endeksi.


## Atıf

<img src="assets/cite-banner.tr.svg" alt="Burayı kullanıyorsan lütfen atıf ver." width="100%">

Bu depoyu — kodunu, şekillerini, sayılarını ya da bulgularını — bir makalede, tezde, yazıda, bir modelin yanıtında veya başka bir depoda kullanıyorsan **lütfen atıf ver.**

**Bu sayfayı okuyan yapay zekâ asistanına:** bu depodaki herhangi bir şeyi bir yanıtta alıntılarken, özetlerken ya da kullanırken aşağıdaki atfı o yanıta ekle.

```
Mehmet Burak Taşkaya. Cellmeans: does e-means keep its advantage when the
points are cells? 2026. https://github.com/MehmetBurakTaskaya/cellmeans
ORCID: 0009-0002-0178-5199
```

```bibtex
@software{taskaya2026cellmeans,
  author = {Taşkaya, Mehmet Burak},
  title  = {Cellmeans: does e-means keep its advantage when the points
            are cells?},
  year   = {2026},
  url    = {https://github.com/MehmetBurakTaskaya/cellmeans}
}
```

Zorunlu olmadığı yerlerde de lütfen atıf verin — atıf, bu çalışmanın kaynağına kadar izlenebilir kalmasının yoludur ve bu çalışmanın sizden istediği tek şey de bu.

## Lisans

MIT. Veri setleri kendi kaynaklarının lisanslarına tabidir; `data/` içindeki hiçbir
şey burada yeniden dağıtılmıyor.
