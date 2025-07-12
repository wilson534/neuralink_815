import numpy as np
import self
from openvino import Core
from whisper.audio import load_audio, log_mel_spectrogram
from whisper.tokenizer import get_tokenizer

class WhisperOVRunner:
    def __init__(self,
                 encoder_path="output/openvino_encoder_model.xml",
                 decoder_path="output/openvino_decoder_model.xml",
                 device="AUTO",  # 改为AUTO让系统智能选择设备
                 max_tokens=100,
                 language="zh",
                 target_length=3000):
        self.core = Core()
        
        # 智能设备选择和模型编译（一步完成，避免重复编译）
        self.optimal_device, self.encoder_model, self.decoder_model = self._compile_models_with_fallback(
            encoder_path, decoder_path, device
        )
        
        self.tokenizer = get_tokenizer(multilingual=True, language=language, task="transcribe")
        self.SOT = self.tokenizer.sot
        self.EOT = self.tokenizer.eot
        self.MAX_TOKENS = max_tokens
        self.target_length = target_length  # 模型输入时间步长固定3000
        
        # 记录设备信息用于性能监控
        self.device_info = self._get_device_info()

    def _compile_models_with_fallback(self, encoder_path, decoder_path, preferred_device="AUTO"):
        """智能设备选择和模型编译，带自动回退机制"""
        available_devices = self.core.available_devices
        
        # 设备优先级列表：NPU > Intel GPU > 其他GPU > CPU
        device_priority = []
        
        # NPU优先级最高（Intel AI PC特色）
        if "NPU" in available_devices:
            device_priority.append("NPU")
        
        # 添加Intel GPU
        gpu_devices = [d for d in available_devices if "GPU" in d]
        intel_gpus = []
        other_gpus = []
        
        for gpu in gpu_devices:
            try:
                device_name = self.core.get_property(gpu, "FULL_DEVICE_NAME")
                if "intel" in device_name.lower():
                    intel_gpus.append(gpu)
                else:
                    other_gpus.append(gpu)
            except:
                other_gpus.append(gpu)
        
        device_priority.extend(intel_gpus)
        device_priority.extend(other_gpus)
        device_priority.append("CPU")  # CPU作为最后回退
        
        # 逐个尝试设备，编译模型
        last_error = None
        for device in device_priority:
            try:
                print(f"尝试在 {device} 上编译Whisper模型...")
                encoder_model = self.core.compile_model(encoder_path, device)
                decoder_model = self.core.compile_model(decoder_path, device)
                print(f"✅ 成功在 {device} 上编译模型")
                return device, encoder_model, decoder_model
            except Exception as e:
                last_error = e
                print(f"❌ {device} 编译失败: {str(e)[:100]}...")
                continue
        
        # 如果所有设备都失败，强制在CPU上重试（应该总是能成功）
        try:
            print("⚠️ 所有优选设备失败，强制使用CPU...")
            encoder_model = self.core.compile_model(encoder_path, "CPU")
            decoder_model = self.core.compile_model(decoder_path, "CPU")
            return "CPU", encoder_model, decoder_model
        except Exception as final_error:
            raise RuntimeError(f"无法在任何设备上编译模型。最后错误: {str(final_error)}")
    
    def _select_optimal_device_with_fallback(self, preferred_device, encoder_path, decoder_path):
        """兼容性方法（已弃用，使用_compile_models_with_fallback代替）"""
        device, _, _ = self._compile_models_with_fallback(encoder_path, decoder_path, preferred_device)
        return device
    
    def _select_optimal_device(self, preferred_device="AUTO"):
        """保留原方法作为备用（已弃用）"""
        return self._select_optimal_device_with_fallback(preferred_device, "dummy", "dummy")
    
    def _get_device_info(self):
        """获取当前使用设备的详细信息"""
        try:
            device_name = self.core.get_property(self.optimal_device, "FULL_DEVICE_NAME")
            return {
                "device": self.optimal_device,
                "name": device_name,
                "optimization": "Intel NPU加速" if "NPU" in self.optimal_device else 
                               "Intel GPU加速" if "GPU" in self.optimal_device else 
                               "Intel CPU优化"
            }
        except:
            return {
                "device": self.optimal_device,
                "name": f"Intel {self.optimal_device}",
                "optimization": "Intel硬件优化"
            }


    def pad_or_trim_mel(self, mel):
        # mel shape: [batch, n_mels=80, time_steps]
        _, n_mels, t = mel.shape
        if t == self.target_length:
            return mel
        elif t > self.target_length:
            return mel[:, :, :self.target_length]
        else:
            pad_width = self.target_length - t
            pad_shape = ((0, 0), (0, 0), (0, pad_width))
            return np.pad(mel, pad_shape, mode='constant', constant_values=0)

    def transcribe(self, audio_path):
        # Step 1: 加载音频，转 mel 频谱
        audio = load_audio(audio_path)
        mel = log_mel_spectrogram(audio).numpy()[np.newaxis, ...]
        mel = self.pad_or_trim_mel(mel)

        # Step 2: encoder 推理 (NPU/GPU加速)
        encoder_input = {self.encoder_model.input(0): mel}
        encoder_output = self.encoder_model(encoder_input)[self.encoder_model.output(0)]

        # Step 3: decoder 推理（逐 token 解码，NPU/GPU加速）
        tokens = [self.SOT]
        for _ in range(self.MAX_TOKENS):
            decoder_inputs = {
                self.decoder_model.input(0): np.array([tokens], dtype=np.int32),  # decoder_input_ids
                self.decoder_model.input(1): encoder_output  # encoder_hidden_states
            }
            out = self.decoder_model(decoder_inputs)
            logits = out[self.decoder_model.output(0)]
            next_token = int(np.argmax(logits[0, -1]))  # 取最后一个 token 的预测，转换为Python int
            if next_token == self.EOT:
                break
            tokens.append(next_token)

        # Step 4: token → 文本
        text = self.tokenizer.decode(tokens[1:])  # 去掉起始 token
        return text

    def get_performance_stats(self):
        """获取推理性能统计"""
        return {
            "device": self.optimal_device,
            "device_info": self.device_info,
            "acceleration": "NPU" if "NPU" in self.optimal_device else 
                           "GPU" if "GPU" in self.optimal_device else "CPU"
        }


# 创建全局实例，支持NPU加速
whisper_runner = WhisperOVRunner()

def transcribe_with_openvino(audio_path):
    """使用Intel NPU/GPU优化的语音识别"""
    return whisper_runner.transcribe(audio_path)

def get_whisper_device_info():
    """获取语音识别设备信息"""
    return whisper_runner.get_performance_stats()

