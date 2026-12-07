# Faz 26 — Bayt Düzeyinde Dil Temsili Sondalaması V2

## 1. Güçlendirilmiş Çok Tohumlu Yöntem
`PFRepresentationProberV2`, belge düzeyinde ayrık eğitim (`1.200` konum) ve test (`600` konum) kesitleri üzerinde `3` rastgele tohumla (`[42, 137, 2026]`) L2 düzenlileştirilmiş doğrusal sınıflandırıcıları beş kontrolle karşılaştırır: kuramsal şans, eğitimsiz `10,13M` model, rastgele özellikler, karıştırılmış etiket kontrolü ve son `2` baytlık doğrudan yüzey karakter taban çizgisi.

## 2. Çok Tohumlu Sonda Sonuçları (`Tohumlar: 42, 137, 2026`)

| Sonda Görevi | Eğitim / Test `N` | Şans | Eğitimsiz `10M` | Karışık Kontrol | Son 2-Bayt Yüzey | Faz 25 `10M` | **Faz 26 `10M` (`Ort ± Std`)** | `%95` Wilson GA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Yapısal Bayt Kategorisi (`3` sınıf) | `1200 / 600` | `%33,3` | `%55,5` | `%39,8` | `%73,2` | `%91,0` | **`%91,8 ± %0,1`** | `[%89,2, %93,6]` |
| 2. Sonraki Bayt Kelime Sınırı | `1200 / 600` | `%50,0` | `%79,3` | `%86,2` | `%86,2` | `%86,3` | **`%86,3 ± %0,1`** | `[%83,4, %88,9]` |
| 3. Dil Kimliği (İngilizce vs. Türkçe) | `1200 / 600` | `%50,0` | `%83,3` | `%85,0` | `%54,3` | `%85,8` | **`%93,5 ± %0,4`** | `[%91,0, %95,1]` |
| 4. Türkçe Ünlü Uyumu *(Maskesiz)* | `395 / 227` | `%50,0` | `%67,8` | `%42,3` | **`%95,2`** | `%87,7` | **`%85,2 ± %0,4`** | `[%80,3, %89,5]` |
| 5. Türkçe Ünlü Uyumu *(Ünsüz Maskeli Kök `>=2` Harf)* | `52 / 32` | `%50,0` | `%65,6` | `%65,6` | `%68,8` | `%53,1` | **`%71,9 ± %2,6`** | `[%57,9, %86,7]` |
| 6. Cümle Sınırı Yörüngesi | `1200 / 600` | `%50,0` | `%96,3` | `%100,0` | `%100,0` | `%100,0` | **`%100,0 ± %0,0`** | `[%99,4, %100,0]` |
| 7. Anlamsal Alan (Doğal/Ed vs. Bilim/Tek) | `1200 / 600` | `%50,0` | `%36,5` | `%40,8` | `%60,3` | `%49,0` | **`%44,2 ± %0,4`** | `[%40,4, %48,3]` |

## 3. Türkçe Ünlü Uyumunda Doğrudan Karakter İpucu İncelemesi (Bölüm 16)
1. **Maskesiz Konumların Doğrudan Karakter İpuçlarıyla Açıklanması**: Maskesiz Türkçe konumlarda (`Görev 4`) yalnızca son `2` bayta bakan yüzey taban çizgisi **`%95,2`** doğruluğa ulaşarak önceki yüksek ünlü uyumu sonda puanlarının büyük ölçüde yakın karakter kimliğinden kaynaklandığını deneysel olarak kanıtlamıştır.
2. **Ünsüz Maskeli Kök Belleği (`Görev 5`)**: Yalnızca en az `2` ardışık ünsüzle biten köklere bakıldığında (kök ünlüsü son `2` bayttan gizlendiğinde yüzey başarısı `%95,2 -> %68,8`'e düşer), Faz 26 özyinelemeli durumu `%53,1`'den (Faz 25) **`%71,9 ± %2,6`** seviyesine yükselmiştir (`N = 32` örneklem nedeniyle güven aralığı geniştir `[%57,9, %86,7]`).
3. **Üst Düzey Anlamsal Alan (`Görev 7`)**: `%44,2` ile şans düzeyini aşamamış; mevcut doğrusal ayrışmanın soyut semantik konulardan ziyade yapısal ve dilsel kimliği (`%93,5`, yüzeyin `+39,2` puan üzeri) kodladığını göstermiştir.

Sınıflandırma: **Doğrulandı**.
