# Kritik İstem Koşullama Araştırması

[`PFPromptConditioningInvestigator.swift`](../../Sources/PFTraining/PFPromptConditioningInvestigator.swift) üzerinden yapılan adli analiz dört kök nedeni doğrulamıştır:

1. **Son İstem Baytının Çift Beslenmesi Hatası**: Eski çıkarım kodu son bayt $x_T$'nin lojitlerini atıp $x_T$'yi ikinci kez besleyerek `"Hello, how are you??"` ve bozuk UTF-8 devam baytları üretmiştir (`Ortalama JSD bozulması = 0,0891` nat; matematik isteminde `0,2762` nat).
2. **Derlem Tekdüzeliği**: Faz 24 derleminin %99,89 İngilizce ve >%96 `roff` kılavuzlarından oluşması.
3. **V1 Bağlam-Kör Aşamaları**: İlk 3 aşamanın yalnızca anlık baytı görmesi (`V2-10M`'de bellek modülasyonuyla giderildi).
4. **Artımlı ve Tam Dizi Eşdeğerliği**: Artımlı `forwardStep` ile tam dizi `forwardSequence` olasılık dağılımları eşdeğerdir (`JSD < 1e-3`). İstemler boş duruma kıyasla `JSD > 0,63` nat ayrışma üretmekte olup Türkçe istem öz-NLL değeri `8,8456` nattan **`2,6115` nata** düşmüştür.
