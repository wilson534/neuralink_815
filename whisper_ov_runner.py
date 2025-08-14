import os
import time
import numpy as np
from openvino import Core
from whisper.audio import load_audio, log_mel_spectrogram
from whisper.tokenizer import get_tokenizer
try:
    import psutil  # 可选：系统资源信息
except Exception:
    psutil = None


def _get_gpu_util_percent() -> float | None:
    """在 Windows 上尝试采样 GPU 占用。仅当设置 ENABLE_GPU_COUNTERS=1 时启用。
    优先使用 nvidia-smi；否则尝试 PowerShell 的 GPU Engine 计数器。
    失败返回 None。
    """
    if os.environ.get("ENABLE_GPU_COUNTERS", "0") != "1":
        return None
    # 1) NVIDIA SMI
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.0,
        )
        if r.returncode == 0 and r.stdout.strip():
            vals = [float(v) for v in r.stdout.strip().splitlines() if v.strip()]
            if vals:
                return max(0.0, min(100.0, sum(vals) / len(vals)))
    except Exception:
        pass
    # 2) Windows PowerShell GPU Engine 计数器（适用于多数驱动，含 Intel/AMD/NVIDIA）
    try:
        import subprocess
        ps_cmd = (
            "(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue)"
            ".CounterSamples | % { $_.CookedValue } | Measure-Object -Average | Select -ExpandProperty Average"
        )
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if r.returncode == 0 and r.stdout.strip():
            val = float(r.stdout.strip())
            return max(0.0, min(100.0, val))
    except Exception:
        pass
    return None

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
        (
            self.optimal_device,
            self.encoder_model,
            self.decoder_model,
            self.encoder_device,
            self.decoder_device,
        ) = self._compile_models_with_fallback(encoder_path, decoder_path, device)
        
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
        
        # 设备优先级列表（安全回退）：Intel GPU > 其他GPU > CPU
        # 如需尝试 NPU，请设置环境变量 ENABLE_NPU_WHISPER=1
        device_priority = []
        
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

        # 可选启用 NPU（默认关闭）
        try_npu = os.environ.get("ENABLE_NPU_WHISPER", "0") == "1"
        if try_npu and "NPU" in available_devices:
            device_priority.insert(0, "NPU")

        device_priority.append("CPU")  # CPU作为最后回退
        
        # 逐个尝试设备，编译模型
        last_error = None
        for device in device_priority:
            try:
                print(f"尝试在 {device} 上编译Whisper模型...")
                compile_cfg = {}
                # 为 GPU 提供更友好的配置（FP16 / 缓存）
                if "GPU" in device:
                    try:
                        os.makedirs("ov_cache", exist_ok=True)
                    except Exception:
                        pass
                    compile_cfg = {
                        "CACHE_DIR": "ov_cache",
                        "INFERENCE_PRECISION_HINT": "f16",
                    }
                # 对 encoder 进行静态形状绑定，避免 GPU 上动态维度推断失败
                if "GPU" in device:
                    enc_ir = self.core.read_model(encoder_path)
                    enc_input = enc_ir.inputs[0]
                    try:
                        enc_ir.reshape({enc_input.any_name: [1, 80, self.target_length]})
                    except Exception:
                        # 兼容老接口，直接忽略，按原始形状编译
                        pass
                    encoder_model = self.core.compile_model(enc_ir, device, compile_cfg)
                else:
                    encoder_model = self.core.compile_model(encoder_path, device, compile_cfg)

                # decoder：在GPU上编译前尝试绑定静态形状（与encoder输出对齐）
                try:
                    # 对 NPU 设备优先尝试 INT8 解码器
                    tried_int8 = False
                    if "NPU" in device:
                        int8_path = decoder_path.replace(".xml", "_int8.xml")
                        if os.path.exists(int8_path):
                            try:
                                dec_ir_int8 = self.core.read_model(int8_path)
                                # 形状绑定
                                try:
                                    enc_out_shape = encoder_model.output(0).shape
                                    seq_len = int(enc_out_shape[1]) if len(enc_out_shape) >= 2 else 1500
                                    hidden_size = int(enc_out_shape[2]) if len(enc_out_shape) >= 3 else 384
                                    reshape_map = {}
                                    for inp in dec_ir_int8.inputs:
                                        try:
                                            rank = len(inp.get_partial_shape()) if hasattr(inp, "get_partial_shape") else len(inp.partial_shape)
                                        except Exception:
                                            try:
                                                rank = len(inp.partial_shape)
                                            except Exception:
                                                rank = 0
                                        et = str(inp.get_element_type()).lower()
                                        name = inp.any_name
                                        if rank == 2 and ("i32" in et or "i64" in et):
                                            reshape_map[name] = [1, 1]
                                        if rank == 3 and ("f16" in et or "f32" in et or "float" in et or "i8" in et or "u8" in et):
                                            reshape_map[name] = [1, seq_len, hidden_size]
                                    if len(reshape_map) > 0:
                                        dec_ir_int8.reshape(reshape_map)
                                except Exception:
                                    pass
                                cfg_i8 = dict(compile_cfg)
                                cfg_i8["INFERENCE_PRECISION_HINT"] = "i8"
                                decoder_model = self.core.compile_model(dec_ir_int8, device, cfg_i8)
                                print(f"✅ 成功在 {device} 上编译 INT8 解码器")
                                return device, encoder_model, decoder_model, device, device
                            except Exception as _:
                                tried_int8 = True
                                # 继续尝试原始精度解码器
                                pass

                    # 原始精度解码器
                    dec_ir = self.core.read_model(decoder_path)
                    try:
                        enc_out_shape = encoder_model.output(0).shape  # [1, seq_len, hidden]
                        seq_len = int(enc_out_shape[1]) if len(enc_out_shape) >= 2 else 1500
                        hidden_size = int(enc_out_shape[2]) if len(enc_out_shape) >= 3 else 384
                        reshape_map = {}
                        for inp in dec_ir.inputs:
                            try:
                                rank = len(inp.get_partial_shape()) if hasattr(inp, "get_partial_shape") else len(inp.partial_shape)
                            except Exception:
                                # 兼容不同OpenVINO版本接口
                                try:
                                    rank = len(inp.partial_shape)
                                except Exception:
                                    rank = 0
                            et = str(inp.get_element_type()).lower()
                            name = inp.any_name
                            # input_ids: [1, 1] (i32/i64)
                            if rank == 2 and ("i32" in et or "i64" in et):
                                reshape_map[name] = [1, 1]
                            # encoder_hidden_states: [1, seq_len, hidden] (f16/f32)
                            if rank == 3 and ("f16" in et or "f32" in et or "float" in et):
                                reshape_map[name] = [1, seq_len, hidden_size]
                        if len(reshape_map) > 0:
                            dec_ir.reshape(reshape_map)
                    except Exception:
                        # 若形状推断失败，按原IR直接编译
                        pass
                    decoder_model = self.core.compile_model(dec_ir, device, compile_cfg)
                    print(f"✅ 成功在 {device} 上编译模型")
                    return device, encoder_model, decoder_model, device, device
                except Exception as dec_err:
                    # 若 decoder 在 GPU/NPU 上失败，回退到 CPU（encoder 仍在原设备）
                    if "GPU" in device or "NPU" in device:
                        # 对 NPU 再尝试一次 INT8 解码器
                        if "NPU" in device:
                            int8_path = decoder_path.replace(".xml", "_int8.xml")
                            if os.path.exists(int8_path):
                                try:
                                    cfg_i8 = {"INFERENCE_PRECISION_HINT": "i8", "CACHE_DIR": "ov_cache"}
                                    dec_ir_int8 = self.core.read_model(int8_path)
                                    decoder_model = self.core.compile_model(dec_ir_int8, device, cfg_i8)
                                    print(f"✅ 编译成功：encoder={device}, decoder=INT8@{device}")
                                    return device, encoder_model, decoder_model, device, device
                                except Exception:
                                    pass
                            # 优先尝试 HETERO NPU+GPU
                            try:
                                print("⚠️ 尝试 HETERO:NPU,GPU 调度解码器...")
                                hetero_cfg = dict(compile_cfg)
                                hetero_cfg.setdefault("CACHE_DIR", "ov_cache")
                                dec_ir_hetero = self.core.read_model(decoder_path)
                                hetero_ng = self.core.compile_model(dec_ir_hetero, "HETERO:NPU,GPU", hetero_cfg)
                                print("✅ 编译成功：encoder=NPU, decoder=HETERO(NPU+GPU)")
                                return "NPU+GPU", encoder_model, hetero_ng, device, "HETERO(NPU+GPU)"
                            except Exception:
                                pass
                            # 尝试使用 GPU 编译解码器
                            try:
                                print("⚠️ NPU 解码器失败，尝试在 GPU 上编译解码器...")
                                gpu_cfg = {"INFERENCE_PRECISION_HINT": "f16", "CACHE_DIR": "ov_cache"}
                                dec_ir_gpu = self.core.read_model(decoder_path)
                                decoder_model = self.core.compile_model(dec_ir_gpu, "GPU", gpu_cfg)
                                print("✅ 编译成功：encoder=NPU, decoder=GPU")
                                return "NPU+GPU", encoder_model, decoder_model, device, "GPU"
                            except Exception:
                                pass
                            # 额外尝试：AUTO 调度 NPU+CPU
                            try:
                                print("⚠️ 尝试 AUTO:NPU,CPU 调度解码器...")
                                auto_cfg = dict(compile_cfg)
                                auto_cfg.setdefault("CACHE_DIR", "ov_cache")
                                dec_ir_auto = self.core.read_model(decoder_path)
                                auto_model = self.core.compile_model(dec_ir_auto, "AUTO:NPU,CPU", auto_cfg)
                                print(f"✅ 编译成功：encoder={device}, decoder=AUTO(NPU,CPU)")
                                return f"{device}+AUTO", encoder_model, auto_model, device, "AUTO(NPU,CPU)"
                            except Exception:
                                pass
                        try:
                            print("⚠️ decoder 在", device, "上编译失败，回退到 CPU 或 HETERO...")
                            cpu_threads = int(os.environ.get("WHISPER_CPU_THREADS", "8"))
                            cpu_cfg = {"CPU_THREADS_NUM": str(cpu_threads), "INFERENCE_NUM_THREADS": cpu_threads}
                            # 优先尝试 HETERO 让部分子图跑 CPU
                            try:
                                dec_ir = self.core.read_model(decoder_path)
                                hetero = self.core.compile_model(dec_ir, f"HETERO:{device},CPU", cpu_cfg)
                                print(f"✅ 编译成功：encoder={device}, decoder=HETERO({device}+CPU)")
                                return f"{device}+CPU", encoder_model, hetero, device, f"HETERO({device}+CPU)"
                            except Exception:
                                decoder_model = self.core.compile_model(decoder_path, "CPU", cpu_cfg)
                                print(f"✅ 编译成功：encoder={device}, decoder=CPU")
                                return f"{device}+CPU", encoder_model, decoder_model, device, "CPU"
                        except Exception as cpu_err:
                            # 继续外层失败逻辑
                            raise cpu_err
                    else:
                        raise dec_err
            except Exception as e:
                last_error = e
                print(f"❌ {device} 编译失败: {str(e)[:100]}...")
                continue
        
        # 如果所有设备都失败，强制在CPU上重试（应该总是能成功）
        try:
            print("⚠️ 所有优选设备失败，强制使用CPU...")
            encoder_model = self.core.compile_model(encoder_path, "CPU")
            decoder_model = self.core.compile_model(decoder_path, "CPU")
            return "CPU", encoder_model, decoder_model, "CPU", "CPU"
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
            # 当为混合设备（如 GPU+CPU）时，范围化展示
            dev = self.optimal_device
            try:
                device_name = self.core.get_property(self.encoder_device, "FULL_DEVICE_NAME")
            except Exception:
                device_name = self.core.get_property(dev if isinstance(dev, str) else "CPU", "FULL_DEVICE_NAME")
            return {
                "device": self.optimal_device,
                "name": device_name,
                "encoder_device": getattr(self, "encoder_device", dev),
                "decoder_device": getattr(self, "decoder_device", dev),
                "optimization": (
                    "Intel GPU加速(encoder) + CPU解码" if isinstance(dev, str) and "+CPU" in dev else
                    "Intel NPU加速" if "NPU" in str(dev) else
                    "Intel GPU加速" if "GPU" in str(dev) else
                    "Intel CPU优化"
                )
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
        t_enc_start = time.time()
        encoder_input = {self.encoder_model.input(0): mel}
        encoder_output = self.encoder_model(encoder_input)[self.encoder_model.output(0)]
        enc_ms = (time.time() - t_enc_start) * 1000.0

        # Step 3: decoder 推理（逐 token 解码，NPU/GPU加速）
        tokens = [self.SOT]
        t_dec_start = time.time()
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
        dec_s = time.time() - t_dec_start
        gen_tokens = max(0, len(tokens) - 1)
        tps = (gen_tokens / dec_s) if dec_s > 0 else 0.0

        # Step 4: token → 文本
        text = self.tokenizer.decode(tokens[1:])  # 去掉起始 token
        
        # —— 终端性能打印（设备/内存/吞吐） ——
        try:
            enc_exec = self.encoder_model.get_property("EXECUTION_DEVICES")
        except Exception:
            enc_exec = self.encoder_device
        try:
            dec_exec = self.decoder_model.get_property("EXECUTION_DEVICES")
        except Exception:
            dec_exec = self.decoder_device

        mem_str = ""
        cpu_str = ""
        if psutil is not None:
            try:
                vm = psutil.virtual_memory()
                mem_str = f" | MEM {vm.used/1024/1024/1024:.1f}GB/{vm.total/1024/1024/1024:.1f}GB ({vm.percent:.0f}%)"
                cpu_pct = psutil.cpu_percent(interval=0.0)
                cpu_str = f" | CPU {cpu_pct:.0f}%"
            except Exception:
                pass

        # 设备活跃时长近似（用于替代 NPU/GPU 实时利用率）
        dec_ms = dec_s * 1000.0
        npu_active = 0.0
        gpu_active = 0.0
        enc_exec_str = str(enc_exec)
        dec_exec_str = str(dec_exec)
        if "NPU" in enc_exec_str:
            npu_active += enc_ms
        if "NPU" in dec_exec_str:
            npu_active += dec_ms
        if "GPU" in enc_exec_str:
            gpu_active += enc_ms
        if "GPU" in dec_exec_str:
            gpu_active += dec_ms

        gpu_util = _get_gpu_util_percent()
        gpu_util_str = f" | GPU {gpu_util:.0f}%" if isinstance(gpu_util, float) else ""

        print(
            f"[WHISPER/PERF] device={self.optimal_device} (enc={enc_exec}, dec={dec_exec})"
            f" | enc={enc_ms:.1f}ms | dec={dec_ms:.1f}ms | tokens={gen_tokens} | tps={tps:.2f} tok/s"
            f" | NPU_active~{npu_active:.1f}ms | GPU_active~{gpu_active:.1f}ms"
            f"{gpu_util_str}{cpu_str}{mem_str}"
        )
        return text

    def get_performance_stats(self):
        """获取推理性能统计"""
        return {
            "device": self.optimal_device,
            "device_info": self.device_info,
            "acceleration": "NPU" if "NPU" in self.optimal_device else 
                           "GPU" if "GPU" in self.optimal_device else "CPU"
        }


# 懒加载：首次调用时才编译模型，避免应用启动阶段就尝试编译GPU
_whisper_runner = None

def _get_runner() -> WhisperOVRunner:
    global _whisper_runner
    if _whisper_runner is None:
        _whisper_runner = WhisperOVRunner()
    return _whisper_runner

def transcribe_with_openvino(audio_path):
    """使用Intel NPU/GPU优化的语音识别（按需加载）"""
    return _get_runner().transcribe(audio_path)

def get_whisper_device_info():
    """获取语音识别设备信息（按需加载）"""
    return _get_runner().get_performance_stats()

# —— 可选：启动期GPU可用性探针（用于调试） ——
def probe_whisper_gpu(encoder_path="output/openvino_encoder_model.xml", decoder_path="output/openvino_decoder_model.xml") -> bool:
    try:
        core = Core()
        if "GPU" not in core.available_devices:
            print("[WHISPER GPU PROBE] GPU not in available_devices -> False")
            return False
        cfg = {"INFERENCE_PRECISION_HINT": "f16", "CACHE_DIR": "ov_cache"}

        # 尝试在GPU上编译encoder（静态形状以提高成功率）
        print("[WHISPER GPU PROBE] compile encoder on GPU...")
        enc_ir = core.read_model(encoder_path)
        try:
            enc_ir.reshape({enc_ir.inputs[0].any_name: [1, 80, 3000]})
        except Exception:
            pass
        enc_cm = core.compile_model(enc_ir, "GPU", cfg)

        # 尝试在GPU上编译decoder，失败则回退CPU并视为部分成功
        print("[WHISPER GPU PROBE] compile decoder on GPU...")
        try:
            # 为 decoder 绑定与 encoder 输出一致的静态形状
            dec_ir = core.read_model(decoder_path)
            try:
                enc_out_shape = enc_cm.output(0).shape  # [1, seq_len, hidden]
                seq_len = int(enc_out_shape[1]) if len(enc_out_shape) >= 2 else 1500
                hidden_size = int(enc_out_shape[2]) if len(enc_out_shape) >= 3 else 384
                reshape_map = {}
                for inp in dec_ir.inputs:
                    try:
                        rank = len(inp.get_partial_shape()) if hasattr(inp, "get_partial_shape") else len(inp.partial_shape)
                    except Exception:
                        try:
                            rank = len(inp.partial_shape)
                        except Exception:
                            rank = 0
                    et = str(inp.get_element_type()).lower()
                    name = inp.any_name
                    if rank == 2 and ("i32" in et or "i64" in et):
                        reshape_map[name] = [1, 1]
                    if rank == 3 and ("f16" in et or "f32" in et or "float" in et):
                        reshape_map[name] = [1, seq_len, hidden_size]
                if len(reshape_map) > 0:
                    dec_ir.reshape(reshape_map)
            except Exception:
                pass
            core.compile_model(dec_ir, "GPU", cfg)
            print("[WHISPER GPU PROBE] OK (encoder=GPU, decoder=GPU)")
            return True
        except Exception as dec_err:
            print(f"[WHISPER GPU PROBE] decoder GPU FAIL: {str(dec_err)[:120]}... ; fallback CPU...")
            core.compile_model(decoder_path, "CPU")
            print("[WHISPER GPU PROBE] OK (encoder=GPU, decoder=CPU)")
            return True
    except Exception as e:
        print(f"[WHISPER GPU PROBE] FAIL: {str(e)[:160]}...")
        return False

# —— 可选：启动期NPU可用性探针（用于调试） ——
def probe_whisper_npu(encoder_path="output/openvino_encoder_model.xml", decoder_path="output/openvino_decoder_model.xml") -> bool:
    try:
        core = Core()
        if "NPU" not in core.available_devices:
            print("[WHISPER NPU PROBE] NPU not in available_devices -> False")
            return False
        cfg = {"INFERENCE_PRECISION_HINT": "f16", "CACHE_DIR": "ov_cache"}

        # 编译encoder（静态形状以提高成功率）
        print("[WHISPER NPU PROBE] compile encoder on NPU...")
        enc_ir = core.read_model(encoder_path)
        try:
            enc_ir.reshape({enc_ir.inputs[0].any_name: [1, 80, 3000]})
        except Exception:
            pass
        enc_cm = core.compile_model(enc_ir, "NPU", cfg)

        # 编译decoder，优先尝试 INT8；失败则回退CPU并视为部分成功
        print("[WHISPER NPU PROBE] compile decoder on NPU...")
        try:
            # 优先尝试 INT8 解码器
            int8_path = decoder_path.replace(".xml", "_int8.xml")
            use_int8 = os.path.exists(int8_path)
            dec_ir = core.read_model(int8_path if use_int8 else decoder_path)
            try:
                enc_out_shape = enc_cm.output(0).shape  # [1, seq_len, hidden]
                seq_len = int(enc_out_shape[1]) if len(enc_out_shape) >= 2 else 1500
                hidden_size = int(enc_out_shape[2]) if len(enc_out_shape) >= 3 else 384
                reshape_map = {}
                for inp in dec_ir.inputs:
                    try:
                        rank = len(inp.get_partial_shape()) if hasattr(inp, "get_partial_shape") else len(inp.partial_shape)
                    except Exception:
                        try:
                            rank = len(inp.partial_shape)
                        except Exception:
                            rank = 0
                    et = str(inp.get_element_type()).lower()
                    name = inp.any_name
                    if rank == 2 and ("i32" in et or "i64" in et):
                        reshape_map[name] = [1, 1]
                    if rank == 3 and ("f16" in et or "f32" in et or "float" in et):
                        reshape_map[name] = [1, seq_len, hidden_size]
                if len(reshape_map) > 0:
                    dec_ir.reshape(reshape_map)
            except Exception:
                pass
            cfg_local = dict(cfg)
            if use_int8:
                cfg_local["INFERENCE_PRECISION_HINT"] = "i8"
            core.compile_model(dec_ir, "NPU", cfg_local)
            print("[WHISPER NPU PROBE] OK (encoder=NPU, decoder=NPU" + (" INT8" if use_int8 else "") + ")")
            return True
        except Exception as dec_err:
            print(f"[WHISPER NPU PROBE] decoder NPU FAIL: {str(dec_err)[:120]}... ; try HETERO NPU+CPU...")
            # 先尝试 HETERO NPU+GPU
            try:
                hetero_cfg = {"INFERENCE_PRECISION_HINT": "f16", "CACHE_DIR": "ov_cache"}
                dec_ir_hetero = core.read_model(decoder_path)
                core.compile_model(dec_ir_hetero, "HETERO:NPU,GPU", hetero_cfg)
                print("[WHISPER NPU PROBE] OK (encoder=NPU, decoder=HETERO(NPU+GPU))")
                return True
            except Exception as _:
                pass
            # 尝试 GPU 编译解码器
            try:
                gpu_cfg = {"INFERENCE_PRECISION_HINT": "f16", "CACHE_DIR": "ov_cache"}
                dec_ir_gpu = core.read_model(decoder_path)
                core.compile_model(dec_ir_gpu, "GPU", gpu_cfg)
                print("[WHISPER NPU PROBE] OK (encoder=NPU, decoder=GPU)")
                return True
            except Exception as _:
                pass
            try:
                # 让不可支持的子图自动回退到CPU（仍优先尝试INT8）
                int8_path = decoder_path.replace(".xml", "_int8.xml")
                use_int8 = os.path.exists(int8_path)
                dec_ir = core.read_model(int8_path if use_int8 else decoder_path)
                cfg_local = dict(cfg)
                if use_int8:
                    cfg_local["INFERENCE_PRECISION_HINT"] = "i8"
                het_model = core.compile_model(dec_ir, "HETERO:NPU,CPU", cfg_local)
                print("[WHISPER NPU PROBE] OK (encoder=NPU, decoder=HETERO(NPU+CPU)" + (" INT8" if use_int8 else "") + ")")
                return True
            except Exception as het_err:
                print(f"[WHISPER NPU PROBE] HETERO FAIL: {str(het_err)[:120]}... ; fallback CPU...")
                core.compile_model(decoder_path, "CPU")
                print("[WHISPER NPU PROBE] OK (encoder=NPU, decoder=CPU)")
                return True
    except Exception as e:
        print(f"[WHISPER NPU PROBE] FAIL: {str(e)[:160]}...")
        return False

# 如需在应用启动期直接探测GPU可用性（仅调试用）：
if os.environ.get("WHISPER_GPU_PROBE", "0") == "1":
    probe_whisper_gpu()
if os.environ.get("WHISPER_NPU_PROBE", "0") == "1":
    probe_whisper_npu()

