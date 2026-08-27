import pyttsx3
import time

def init_tts():
    try:
        engine = pyttsx3.init()
        chinese_voice = None
        voices = engine.getProperty('voices')
        for voice in voices:
            if "zh" in voice.id.lower() or "chinese" in voice.name.lower():
                chinese_voice = voice
                break
        if chinese_voice:
            engine.setProperty('voice', chinese_voice.id)
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 1.0)
        return engine
    except Exception as e:
        print(f"❌ TTS引擎初始化失败：{e}")
        return None

def tts_speak(text):
    if not text:
        return
    engine = init_tts()
    if not engine:
        print(f"❌ 语音播报失败：引擎未初始化，仅文字输出：{text}")
        return
    try:
        print(f"🗣️  语音播报：{text}")
        engine.say(text)
        engine.runAndWait()
        engine.stop()
        del engine
    except Exception as e:
        print(f"❌ 语音播报异常：{e}，仅文字输出：{text}")
    finally:
        time.sleep(0.2)