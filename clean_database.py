#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据库清理脚本 - 清理历史对话记录中的技术标记
"""

import sqlite3
import re

def clean_text(text):
    """清理文本中的技术标记"""
    if not text:
        return text
    
    cleaned_text = str(text)
    
    # 第一步：清理所有Whisper相关标记
    whisper_patterns = [
        r'<\|nospeech\|>', r'<\|zh\|>', r'<\|transcribe\|>', r'<\|notimestamps\|>', 
        r'<\|translate\|>', r'<\|en\|>', r'<\|startoftranscript\|>', r'<\|endoftranscript\|>',
        r'\|>', r'<\|', r'\|zh\|', r'\|transcribe\|', r'\|notimestamps\|',
        r'<\|[^|]*\|>', r'\[[^\]]*\]'  # 清理所有 <|xxx|> 和 [xxx] 格式
    ]
    
    for pattern in whisper_patterns:
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE)
    
    # 第二步：清理特殊符号和多余空格
    cleaned_text = re.sub(r'[<>|]+', '', cleaned_text)  # 清理残留的 <|> 符号
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)  # 合并多个空格
    cleaned_text = cleaned_text.strip()
    
    # 第三步：如果清理后为空或只是无意义内容，返回友好提示
    meaningless_content = ['', ' ', '-', '...', '。', '，', '、']
    if not cleaned_text or cleaned_text in meaningless_content:
        return "语音识别内容"
    
    return cleaned_text

def clean_database():
    """清理数据库中的历史数据"""
    try:
        # 连接数据库
        conn = sqlite3.connect('dialogue_log.db')
        cursor = conn.cursor()
        
        # 获取所有记录
        cursor.execute("SELECT ROWID, user_text, reply_text FROM logs")
        rows = cursor.fetchall()
        
        print(f"找到 {len(rows)} 条记录需要清理...")
        
        # 逐条清理并更新
        for row_id, user_text, reply_text in rows:
            # 清理用户输入
            cleaned_user_text = clean_text(user_text)
            
            # 清理AI回复中的JSON等调试信息
            cleaned_reply_text = reply_text
            if '{"name"' in reply_text:
                parts = reply_text.split('{"name"')
                cleaned_reply_text = parts[0].strip()
                if cleaned_reply_text.endswith(','):
                    cleaned_reply_text = cleaned_reply_text[:-1]
            
            # 更新数据库
            cursor.execute(
                "UPDATE logs SET user_text = ?, reply_text = ? WHERE ROWID = ?", 
                (cleaned_user_text, cleaned_reply_text, row_id)
            )
            
            print(f"清理记录 {row_id}: '{user_text[:50]}...' -> '{cleaned_user_text[:50]}...'")
        
        # 提交更改
        conn.commit()
        conn.close()
        
        print("✅ 数据库清理完成！")
        
    except Exception as e:
        print(f"❌ 数据库清理失败: {str(e)}")

if __name__ == "__main__":
    clean_database() 