# db_logger.py
import sqlite3
import re

def init_db():
    conn = sqlite3.connect("dialogue_log.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            timestamp TEXT,
            user_text TEXT,
            reply_text TEXT,
            text_emotion TEXT,
            voice_emotion TEXT,
            intent TEXT,
            suggestion TEXT
        )
    ''')
    conn.commit()
    conn.close()

def clean_text(text):
    """清理文本中的技术标记"""
    if not text:
        return text
    
    cleaned_text = str(text)
    
    # 清理所有Whisper相关标记
    whisper_patterns = [
        r'<\|nospeech\|>', r'<\|zh\|>', r'<\|transcribe\|>', r'<\|notimestamps\|>', 
        r'<\|translate\|>', r'<\|en\|>', r'<\|startoftranscript\|>', r'<\|endoftranscript\|>',
        r'\|>', r'<\|', r'\|zh\|', r'\|transcribe\|', r'\|notimestamps\|',
        r'<\|[^|]*\|>', r'\[[^\]]*\]'  # 清理所有 <|xxx|> 和 [xxx] 格式
    ]
    
    for pattern in whisper_patterns:
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE)
    
    # 清理特殊符号和多余空格
    cleaned_text = re.sub(r'[<>|]+', '', cleaned_text)  # 清理残留的 <|> 符号
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)  # 合并多个空格
    cleaned_text = cleaned_text.strip()
    
    # 繁体转简体（常见字符）
    traditional_to_simplified = {
        '開心': '开心', '學習': '学习', '這': '这', '個': '个', '來': '来', '時': '时',
        '發': '发', '過': '过', '種': '种', '們': '们', '會': '会', '說': '说',
        '現': '现', '國': '国', '對': '对', '長': '长', '業': '业', '間': '间',
        '無': '无', '關': '关', '運': '运', '動': '动', '經': '经', '歷': '历',
        '課': '课', '習': '习', '問': '问', '題': '题', '師': '师', '學': '学',
        '員': '员', '聲': '声', '語': '语', '聽': '听', '見': '见', '講': '讲',
        '話': '话', '認': '认', '識': '识', '為': '为', '與': '与', '進': '进',
        '從': '从', '當': '当', '應': '应', '該': '该', '還': '还', '沒': '没',
        '東': '东', '西': '西', '南': '南', '北': '北', '中': '中', '華': '华',
        '英': '英', '特': '特', '爾': '尔', '這': '这', '樣': '样', '認': '认',
        '為': '为', '覺': '觉', '得': '得', '應': '应', '該': '该', '還': '还',
        '沒': '没', '有': '有', '問': '问', '題': '题', '處': '处', '理': '理',
        '機': '机', '會': '会', '學': '学', '習': '习', '過': '过', '程': '程',
        '開': '开', '始': '始', '結': '结', '束': '束', '進': '进', '行': '行'
    }
    
    for trad, simp in traditional_to_simplified.items():
        cleaned_text = cleaned_text.replace(trad, simp)
    
    # 如果清理后为空或只是无意义内容，返回友好提示
    meaningless_content = ['', ' ', '-', '...', '。', '，', '、']
    if not cleaned_text or cleaned_text in meaningless_content:
        return "语音识别内容" if text and ('<|' in text or '|>' in text) else text
    
    return cleaned_text

def insert_log(timestamp, user_text, reply_text, text_emotion, voice_emotion, intent, suggestion):
    # 在存储前清理文本
    cleaned_user_text = clean_text(user_text)
    
    # 清理AI回复中的JSON调试信息
    cleaned_reply_text = reply_text
    if '{"name"' in str(reply_text):
        parts = str(reply_text).split('{"name"')
        cleaned_reply_text = parts[0].strip()
        if cleaned_reply_text.endswith(','):
            cleaned_reply_text = cleaned_reply_text[:-1]
    
    conn = sqlite3.connect("dialogue_log.db")
    c = conn.cursor()
    c.execute('''
        INSERT INTO logs (
            timestamp, 
            user_text, 
            reply_text, 
            text_emotion, 
            voice_emotion,  
            intent, 
            suggestion
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (timestamp, cleaned_user_text, cleaned_reply_text, text_emotion, voice_emotion, intent, suggestion))
    conn.commit()
    conn.close()