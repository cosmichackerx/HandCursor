<div dir="rtl">

# HandCursor: ہاتھ کے اشاروں سے Windows چلائیں

**اشارہ کریں تو کرسر ہلے، چٹکی لیں تو کلک ہو۔ صرف ویب کیم یا اینڈرائیڈ فون چاہیے۔**

[English README](../README.md) · [ڈاؤن لوڈ](https://github.com/cosmichackerx/HandCursor/releases/latest) · [پراجیکٹ کی دستاویزات](#پراجیکٹ-کی-دستاویزات)

![HandCursor اشارے پہچانتے ہوئے: اشارہ، کلک، رائٹ کلک، اسکرول، ونڈو ہلانا اور AI Lab میں سکھائے گئے اشارے](demo.gif)

HandCursor ایک مفت اور اوپن سورس ماؤس اور کی بورڈ ہے جو کیمرے سے چلتا ہے۔ آپ ماؤس کو چھوئے بغیر کرسر ہلا سکتے ہیں، کلک، ڈریگ اور اسکرول کر سکتے ہیں، ونڈوز بدل سکتے ہیں اور ٹائپ کر سکتے ہیں۔ ہاتھ کی پہچان آپ کے کمپیوٹر پر ہوتی ہے، اس لیے ویڈیو باہر نہیں جاتی۔ یہ Python، Google MediaPipe اور OpenCV سے بنا ہے۔

![HandCursor ایک نظر میں](project/ur/images/infographic-ur.png)

## شروع کیسے کریں

آپ کو Windows 10 یا 11 اور ایک ویب کیم چاہیے، یا اینڈرائیڈ فون اور اس کی USB کیبل۔

1. [تازہ ترین ریلیز](https://github.com/cosmichackerx/HandCursor/releases/latest) سے **HandCursor-portable.exe** ڈاؤن لوڈ کریں۔ Python کی ضرورت نہیں۔
2. اسے الگ فولڈر میں رکھ کر چلائیں۔ آپ کی ترتیبات اور اشارے اسی فولڈر میں محفوظ ہوتے ہیں۔ چاہیں تو اس کی جگہ **HandCursor-windows-x64.zip** لیں، اسے کھولیں (extract) اور **HandCursor.exe** چلائیں۔
3. **Start** دبائیں، یا کسی بھی ایپ سے <bdi dir="ltr">**Ctrl + Alt + H**</bdi> دبائیں۔
4. **Practice** ٹیب میں ہر اشارے کی مشق کریں۔

ایپ code-signed نہیں ہے، اس لیے Windows وارننگ دکھا سکتا ہے۔ اگر آپ کو اس ڈاؤن لوڈ پر بھروسا ہے تو **More info** اور پھر **Run anyway** چنیں۔

سورس کوڈ سے چلانے کے لیے (Python 3.15):

</div>

```powershell
git clone https://github.com/cosmichackerx/HandCursor.git
cd HandCursor
py -3.15 -m pip install -r requirements.txt
py -3.15 main.py
```

<div dir="rtl">

## اشارے

| کام | ہاتھ کی حرکت |
|---|---|
| **کرسر ہلانا** | شہادت کی انگلی سے اشارہ کریں |
| **لیفٹ کلک** | انگوٹھا شہادت کی انگلی کے سرے سے ملائیں، پھر چھوڑ دیں۔ ڈبل کلک کے لیے دو بار |
| **ڈریگ** | چٹکی پکڑے رکھیں، ہاتھ ہلائیں، پھر چھوڑ دیں |
| **رائٹ کلک** | شہادت اور درمیانی انگلی اٹھائیں |
| **اسکرول** | تین انگلیاں اٹھا کر ہاتھ اوپر یا نیچے کریں |
| **ونڈو ہلانا** | ونڈو پر مٹھی بند کریں، ہاتھ ہلائیں، پھر کھول دیں |
| **ونڈو چھپانا** | کھلا ہاتھ تیزی سے نیچے لائیں |
| **سب ونڈوز دیکھنا** | دونوں ہاتھ کھلے رکھیں |
| **کی بورڈ کھولنا** | کھلا ہاتھ نیچے سے سیدھا اوپر اٹھائیں |

## یہ کیسے کام کرتا ہے

![کیمرے سے عمل تک پانچ مرحلے](project/ur/images/pipeline-ur.png)

ایپ اشاروں کو مقررہ ترتیب سے جانچتی ہے اور جو پہلے ملے وہی مانا جاتا ہے:

![فلو چارٹ: ایپ عمل کیسے چنتی ہے](project/ur/images/flowchart-ur.png)

## مائنڈ میپ

![پورے پراجیکٹ کا مائنڈ میپ](project/ur/images/mindmap-ur.png)

## مصنوعی ذہانت اور PEAS

HandCursor ایک **ماڈل پر مبنی ریفلیکس ایجنٹ** (model-based reflex agent) ہے۔

| حصہ | HandCursor میں |
|---|---|
| **کارکردگی (Performance)** | درست اشارہ، کم غلط کلک، ہموار کرسر، تیز جواب |
| **ماحول (Environment)** | ہاتھ، روشنی، پس منظر اور Windows ڈیسک ٹاپ |
| **ایکچوایٹرز (Actuators)** | ماؤس، کی بورڈ، اسکرول اور ونڈو کنٹرول |
| **سینسرز (Sensors)** | ویب کیم یا اینڈرائیڈ فون کا کیمرا |

![HandCursor بطور ماڈل پر مبنی ریفلیکس ایجنٹ](project/ur/images/agent-ur.png)

## <bdi dir="ltr">AI Lab</bdi>: اپنے اشارے سکھائیں

![AI Lab ٹیب، نقلی ہاتھ کے ساتھ](ai-lab.png)

1. **Everyday hand** کو تین بار ریکارڈ کریں: عام طریقے سے اشارہ کریں، چٹکی لیں، اسکرول کریں اور مٹھی بنائیں۔
2. نیا اشارہ شامل کریں، اس کا کام چنیں، اور اسے تین بار ریکارڈ کریں۔
3. **Train** دبائیں۔ تربیت آپ کے کمپیوٹر پر چند سیکنڈ میں ہو جاتی ہے۔

ٹیب آپ کی اپنی ریکارڈنگ پر درستی، recall، precision اور confusion matrix دکھاتا ہے، اور نیٹ ورک کا موازنہ اصولوں سے کرتا ہے۔ صرف ہاتھ کے نقطے محفوظ ہوتے ہیں، تصویریں نہیں۔

![نیٹ ورک کی تربیت اور جانچ](project/ur/images/training-ur.png)

## پراجیکٹ کی دستاویزات

| دستاویز | اردو | English |
|---|---|---|
| رپورٹ (PEAS سمیت) | [PDF](project/ur/HandCursor-Report-UR.pdf) | [PDF](project/en/HandCursor-Report-EN.pdf) |
| وائیوا کے 38 سوال اور جواب | [PDF](project/ur/HandCursor-Viva-UR.pdf) | [PDF](project/en/HandCursor-Viva-EN.pdf) |
| پریزنٹیشن | [PowerPoint](project/ur/HandCursor-Slides-UR.pptx) · [PDF](project/ur/HandCursor-Slides-UR.pdf) | [PowerPoint](project/en/HandCursor-Slides-EN.pptx) · [PDF](project/en/HandCursor-Slides-EN.pdf) |
| مائنڈ میپ، فلو چارٹ اور انفوگرافک | [تصاویر](project/ur/images) | [Images](project/en/images) |

## عام سوال

**کیا خاص ہارڈویئر چاہیے؟** نہیں۔ عام ویب کیم یا USB کیبل سے جڑا اینڈرائیڈ فون کافی ہے۔

**کیا میری ویڈیو اپ لوڈ ہوتی ہے؟** نہیں۔ سارا کام آپ کے کمپیوٹر پر ہوتا ہے۔

**کیا یہ Mac یا Linux پر چلتا ہے؟** ابھی نہیں۔

**غلطی سے کلک ہو جاتے ہیں؟** **Cursor** ٹیب میں **Pinch reach** کم کریں۔ اگر چٹکی پہچانی نہ جائے تو اسے بڑھائیں۔

## لائسنس

HandCursor [MIT لائسنس](../LICENSE) کے تحت دستیاب ہے۔ ہاتھ ڈھونڈنے والا ماڈل Google کے [MediaPipe](https://github.com/google-ai-edge/mediapipe) کا ہے۔

</div>
