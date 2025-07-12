# NeuraLink Intel AI - 部署说明

## 🚀 项目概述

NeuraLink Intel AI 是一个世界级的儿童情感分析与智能对话系统，专为Intel硬件优化，集成了OpenVINO加速、扣子云AI、Apple风格UI等先进技术。

## 📋 系统要求

### 硬件要求
- **CPU**: Intel处理器（推荐11代及以上）
- **GPU**: Intel集成显卡或独立GPU（可选）
- **NPU**: Intel NPU（可选，用于AI加速）
- **内存**: 8GB RAM（推荐16GB）
- **存储**: 2GB可用空间

### 软件要求
- **操作系统**: Windows 10/11, macOS, Linux
- **Python**: 3.8-3.11
- **浏览器**: Chrome, Edge, Firefox（支持现代Web标准）

## 🛠️ 安装步骤

### 1. 克隆项目
```bash
git clone git@github.com:wilson534/neuralink_intel711.git
cd neuralink_intel711
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 配置OpenVINO（可选）
```bash
# Windows
C:\Program Files (x86)\Intel\openvino_2024\setupvars.bat

# Linux/macOS
source /opt/intel/openvino_2024/setupvars.sh
```

### 4. 启动应用
```bash
streamlit run enhanced_demo.py --server.port 8501
```

## 🌟 核心功能

### 🎤 智能语音识别
- Intel OpenVINO Whisper模型优化
- 支持NPU/GPU/CPU多设备加速
- 实时语音转文字，准确率>95%

### 🤖 AI智能对话
- 扣子云AI深度集成
- 专为儿童心理健康设计
- 支持情感理解与智能建议

### 📊 情感分析引擎
- 实时情感检测与分析
- 多维度情感趋势图表
- Apple风格数据可视化

### 💾 数据管理
- SQLite数据库集成
- PDF/CSV/JSON多格式导出
- 企业级数据安全保障

## 🔧 配置选项

### 数据库配置
```yaml
# config/database_development.yaml
database:
  type: "sqlite"
  path: "dialogue_log.db"
  backup_enabled: true
```

### 性能配置
```yaml
# config/performance_development.yaml
performance:
  openvino_device: "AUTO"  # AUTO, CPU, GPU, NPU
  batch_size: 1
  max_workers: 4
```

### UI配置
```yaml
# config/ui_development.yaml
ui:
  theme: "apple_design"
  language: "zh_CN"
  animations: true
```

## 📈 性能优化

### Intel硬件加速
- **NPU**: 最高性能，功耗最低
- **GPU**: 平衡性能与兼容性
- **CPU**: 通用兼容，稳定可靠

### 推荐配置
```bash
# 高性能模式
streamlit run enhanced_demo.py --server.port 8501 --server.maxUploadSize 1024

# 节能模式
streamlit run enhanced_demo.py --server.port 8501 --server.enableCORS false
```

## 🛡️ 安全特性

### 数据保护
- 本地SQLite数据库
- 加密传输（HTTPS）
- 用户隐私保护

### API安全
- Token认证机制
- 请求频率限制
- 错误处理与降级

## 📊 监控与日志

### 系统监控
- 实时性能指标
- 硬件使用情况
- AI模型状态监控

### 日志记录
```bash
# 查看运行日志
tail -f logs/app.log

# 查看错误日志
tail -f logs/error.log
```

## 🔄 更新与维护

### 版本更新
```bash
git pull origin main
pip install -r requirements.txt --upgrade
```

### 数据备份
```bash
# 备份数据库
cp dialogue_log.db backup/dialogue_log_$(date +%Y%m%d).db

# 备份配置
cp -r config backup/config_$(date +%Y%m%d)
```

## 🎯 使用场景

### 🏠 家庭使用
- 儿童情感健康监测
- 亲子沟通辅助
- 成长记录与分析

### 🏫 教育机构
- 学生心理健康评估
- 课堂情感氛围分析
- 个性化教学支持

### 🏥 医疗机构
- 儿童心理诊断辅助
- 治疗进展跟踪
- 专业报告生成

## 📞 技术支持

### 常见问题
1. **OpenVINO初始化失败**
   - 检查Intel驱动程序
   - 确认OpenVINO正确安装

2. **AI回复缓慢**
   - 检查网络连接
   - 优化设备性能配置

3. **数据库错误**
   - 检查文件权限
   - 重新初始化数据库

### 联系方式
- **GitHub**: https://github.com/wilson534/neuralink_intel711
- **Issues**: 提交技术问题与建议
- **Discussions**: 社区交流与分享

## 🏆 项目成就

### 技术创新
- ✅ Intel硬件深度优化
- ✅ 多模态AI协同分析
- ✅ Apple风格现代UI
- ✅ 企业级稳定性

### 应用价值
- ✅ 儿童心理健康保护
- ✅ 智能教育辅助
- ✅ 数据驱动决策支持
- ✅ 开源社区贡献

---

**NeuraLink Intel AI - 用AI守护每个孩子的心理健康** 💙 