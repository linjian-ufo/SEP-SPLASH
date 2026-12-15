use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::Read,
    net::Ipv4Addr,
    path::{Path, PathBuf},
    time::Duration,
};

pub const DEFAULT_CTX: u32 = 524288;
#[derive(Parser)]
#[command(
    version,
    about = "Splash 4090 D · Windows / SM89 SASS / Seppia DFlash2",
    disable_help_subcommand = true
)]
pub struct Cli {
    #[arg(
        long,
        global = true,
        help = "模型目录配置，默认读取程序旁的 models.json"
    )]
    pub config: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Option<Action>,
}
#[derive(Subcommand)]
pub enum Action {
    #[command(about = "启动模型和本地聊天页")]
    Serve(Box<Serve>),
    #[command(about = "显示模型编号、文件和投影状态")]
    List,
    #[command(about = "检查模型、CUDA 驱动、动态库和密钥文件")]
    Doctor,
    #[command(about = "安全停止空闲的 Splash 服务")]
    Stop {
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
}

#[derive(Clone, Debug, Args)]
pub struct Serve {
    #[arg(
        short,
        long,
        default_value = "1",
        help = "编号、模型 ID，或与 --model-dir 一起指定自定义名称"
    )]
    pub model: String,
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    #[arg(long)]
    pub draft_model: Option<PathBuf>,
    #[arg(long)]
    pub mmproj: Option<PathBuf>,
    #[arg(long)]
    pub lora: Option<PathBuf>,
    #[arg(long)]
    pub language_only: bool,
    #[arg(long,default_value="512K",value_parser=context)]
    pub max_context: u32,
    #[arg(long,default_value="10m",value_parser=duration)]
    pub idle_release: Duration,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: Ipv4Addr,
    #[arg(long,default_value_t=8080,value_parser=clap::value_parser!(u16).range(1..))]
    pub port: u16,
    #[arg(long)]
    pub no_browser: bool,
    #[arg(long)]
    pub no_webui: bool,
    #[arg(long)]
    pub api_key_file: Option<PathBuf>,
    #[arg(long,help="GPU 权重与工作区预算，如 44G",value_parser=budget)]
    pub max_memory: Option<u64>,
    #[arg(long, help = "使用 CPU 暂存逐层嵌入表，用于对照")]
    pub host_ple: bool,
    #[arg(long, default_value = "auto", value_parser = ["auto","off","packed","up","down","dense","experts","prefill","decode","qsa"],
          help = "4090 D 机器码，auto 自动选择，off 恢复通用 CUDA，其他选项用于逐项测试")]
    pub machine: String,
    #[arg(long, help = "始终计算完整词表，关闭贪心树验证的候选筛选缓存")]
    pub full_vocab: bool,
    #[arg(
        long,
        help = "禁用 DFlash2 草稿的 Q8_0 转 Q4 加速，主模型始终保留原精度"
    )]
    pub no_draft_q4: bool,
    #[arg(long, help = "结合 DFlash2 与已出现的文本片段，适合复写任务")]
    pub suffix: bool,
    #[arg(long, help = "关闭树验证，保留 DFlash2 线性验证")]
    pub linear: bool,
    #[arg(long)]
    pub gpu_embed: bool,
    #[arg(long, help = "关闭 Splash 在线校准，用固定验证树做对照")]
    pub no_calibration: bool,
    #[arg(long, help = "使用上一轮的候选概率估计验证规模，供吞吐对照")]
    pub lagged_budget: bool,
    #[arg(
        long,
        conflicts_with = "lagged_budget",
        help = "按各档验证规模实测耗时，选择每毫秒预计输出最多的验证树"
    )]
    pub step_table: bool,
    #[arg(
        long,
        default_value_t = 1.0,
        help = "验证一行的相对成本系数，范围 0.1 到 3.0"
    )]
    pub budget_scale: f32,
    #[arg(long,default_value_t=4,value_parser=clap::value_parser!(u8).range(2..=8))]
    pub min_rows: u8,
    #[arg(long,default_value_t=0,value_parser=clap::value_parser!(u32).range(0..=16384))]
    pub prefill_chunk: u32,
    #[arg(long,default_value_t=0,value_parser=clap::value_parser!(u8).range(0..=7))]
    pub draft_len: u8,
    #[arg(long, default_value_t = 1.25)]
    pub tree_temp: f32,
    #[arg(long, default_value_t = 0.95)]
    pub decay: f32,
    #[arg(long,default_value_t=4,value_parser=clap::value_parser!(u8).range(1..=4))]
    pub width: u8,
}
fn context(s: &str) -> Result<u32, String> {
    let s = s.trim().to_ascii_lowercase();
    let n = if let Some(k) = s.strip_suffix('k') {
        k.parse::<u32>().ok().and_then(|i| i.checked_mul(1024))
    } else {
        s.parse().ok()
    };
    n.filter(|x| (1024..=1048576).contains(x))
        .ok_or("上下文需在 1024–1048576 范围内".into())
}
fn duration(s: &str) -> Result<Duration, String> {
    if s == "off" || s == "0" {
        return Ok(Duration::ZERO);
    }
    let (val, mul) = if let Some(t) = s.strip_suffix('m') {
        (t, 60)
    } else if let Some(t) = s.strip_suffix('h') {
        (t, 3600)
    } else {
        (s.trim_end_matches('s'), 1)
    };
    val.parse::<u64>()
        .ok()
        .and_then(|v| v.checked_mul(mul))
        .filter(|&v| v > 0 && v <= 604800)
        .map(Duration::from_secs)
        .ok_or("使用 off、30s、10m 或 1h".into())
}
fn budget(s: &str) -> Result<u64, String> {
    let s = s.trim().to_uppercase();
    let (v, m) = if let Some(x) = s.strip_suffix('G') {
        (x, 1 << 30)
    } else if let Some(x) = s.strip_suffix('M') {
        (x, 1 << 20)
    } else {
        (s.as_str(), 1)
    };
    v.parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(m))
        .filter(|v| *v >= 1 << 30)
        .ok_or("显存预算示例 44G".into())
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub key: String,
    pub label: String,
    pub id: String,
    pub model: PathBuf,
    pub draft: Option<PathBuf>,
    pub vision: Option<PathBuf>,
}
pub fn home() -> Result<PathBuf> {
    Ok(env::current_exe()?.parent().context("缺少程序目录")?.into())
}
pub fn key_path() -> Result<PathBuf> {
    Ok(
        PathBuf::from(env::var_os("APPDATA").context("缺少 APPDATA")?)
            .join("SEP-SPLASH/api-key.txt"),
    )
}
pub fn secret(path: &Path) -> Result<String> {
    let key =
        fs::read_to_string(path).with_context(|| format!("无法读取密钥文件 {}", path.display()))?;
    let key = key.trim_start_matches('\u{feff}').trim();
    ensure!(
        !key.is_empty() && key.bytes().all(|c| (33..=126).contains(&c)),
        "密钥文件应为一行非空 ASCII 文本"
    );
    Ok(key.into())
}
fn check_gguf(path: &Path) -> Result<()> {
    let mut fd = fs::File::open(path).with_context(|| format!("无法读取 {}", path.display()))?;
    let mut head = [0; 8];
    fd.read_exact(&mut head)?;
    ensure!(
        &head[..4] == b"GGUF"
            && [2, 3].contains(&u32::from_le_bytes(head[4..8].try_into()?))
            && fd.metadata()?.len() > 1024,
        "无效的 GGUF 文件 {}",
        path.display()
    );
    Ok(())
}
impl Model {
    /// Keep headroom beyond the observed allocation deltas on this machine.
    /// They apply to the six packaged 512K configurations only.
    pub fn min_free_mib(&self, s: &Serve) -> Option<u64> {
        if s.max_context != DEFAULT_CTX
            || s.language_only
            || s.max_memory.is_some()
            || s.model_dir.is_some()
            || s.mmproj.is_some()
            || s.draft_model.is_some()
        {
            return None;
        }
        let bundled: Vec<Model> =
            serde_json::from_str(include_str!("../config/models.example.json")).ok()?;
        let found = bundled
            .iter()
            .find(|m| m.model == self.model && m.vision == self.vision && m.draft == self.draft)?;
        let base = if found.key == "8" { 27_500 } else { 42_500 };
        let extra = match s.prefill_chunk {
            8193.. => 2200,
            4097.. => 1200,
            2049.. => 600,
            _ => 0,
        };
        Some(base + extra + if s.gpu_embed { 550 } else { 0 })
    }
    // Fixed per-engine at load. A model switch re-reads the actual free VRAM.
    pub fn prefill_chunk(&self, s: &Serve, free_mib: Option<u64>) -> u32 {
        if s.prefill_chunk != 0 {
            return s.prefill_chunk;
        }
        if s.host_ple {
            return 0;
        }
        let (Some(free), Some(floor)) = (free_mib, self.min_free_mib(s)) else {
            return 0;
        };
        match free.saturating_sub(floor) {
            3500.. if floor > 40_000 => 16384,
            2000.. => 8192,
            800.. => 4096,
            _ => 0,
        }
    }
    pub fn verify(&self) -> Result<()> {
        if self.model.is_dir() {
            ensure!(self.model.join("config.json").is_file(), "缺少模型配置");
        } else {
            check_gguf(&self.model)?;
            let name = self.model.file_name().unwrap_or_default().to_string_lossy();
            if let Some((prefix, tail)) = name.rsplit_once("-00001-of-") {
                let total = tail.trim_end_matches(".gguf").parse::<u32>()?;
                ensure!((1..=1024).contains(&total), "分卷数异常");
                for i in 2..=total {
                    check_gguf(
                        &self
                            .model
                            .with_file_name(format!("{prefix}-{i:05}-of-{total:05}.gguf")),
                    )?;
                }
            }
        }
        if let Some(file) = &self.vision {
            check_gguf(file)?;
        }
        if let Some(dir) = &self.draft {
            let cfg = dir.join("config.json");
            let _: Value = serde_json::from_slice(
                &fs::read(&cfg).with_context(|| format!("缺少 {}", cfg.display()))?,
            )?;
            ensure!(
                fs::metadata(dir.join("model.safetensors"))
                    .context("缺少 DFlash2 权重")?
                    .len()
                    > 1024,
                "无效的 DFlash2 文件"
            );
        }
        Ok(())
    }
    pub fn matches(&self, id: &str) -> bool {
        self.id == id || self.key == id
    }
    pub fn card(&self, ctx: u32) -> Value {
        json!({"id":self.id,"object":"model","owned_by":"splash-4090d","created":0,"max_model_len":ctx,
            "context_length":ctx,"input_modalities":if self.vision.is_some(){vec!["text","image"]}else{vec!["text"]},
            "reasoning":{"thinks":true,"default":"high","efforts":["low","high","xhigh"]},
            "limits":{"request_bytes":33554432,"images":16,"image_bytes":16777216,"image_source_pixels":67108864,"pdf_bytes":0,"pdf_pages":0}})
    }
    fn vocab_screen(&self, s: &Serve, free_mib: Option<u64>) -> bool {
        // Keep an additional margin for the 274 MiB auxiliary head.
        // Do not allocate outside a caller's explicit memory cap.
        if s.full_vocab || s.linear || s.host_ple || s.max_memory.is_some() {
            return false;
        }
        match (free_mib, self.min_free_mib(s)) {
            (Some(free), Some(base)) => free >= base + 1024,
            _ => false,
        }
    }
    pub fn native_config(&self, s: &Serve, free_mib: Option<u64>) -> Value {
        json!({"id":self.id,"model":self.model,"vision":self.vision,"draft":self.draft,"lora":s.lora,
            "context":s.max_context,"budget":s.max_memory.unwrap_or(0),"chunk":self.prefill_chunk(s,free_mib),
            "embed_host":!s.gpu_embed,"tree":!s.linear,"mapped":!s.host_ple,"draft_len":s.draft_len,
            "tree_temp":s.tree_temp,"decay":s.decay,"width":s.width,
            "compact_draft":!s.no_draft_q4,"machine":&s.machine,"vocab_screen":self.vocab_screen(s,free_mib),
            "suffix":s.suffix,"current_budget":!s.lagged_budget,"budget_scale":s.budget_scale,"step_table":s.step_table,
            "calibration":!s.no_calibration&&!s.linear&&s.width>1&&s.draft_len==0&&self.draft.is_some(),"min_rows":s.min_rows})
    }
}
pub fn catalog(path: Option<&Path>) -> Result<Vec<Model>> {
    let default = home()?.join("models.json");
    let path = path.unwrap_or(&default);
    let models: Vec<Model> = if path.is_file() {
        serde_json::from_slice(&fs::read(path)?)?
    } else if path == default {
        serde_json::from_str(include_str!("../config/models.example.json"))?
    } else {
        bail!("找不到 {}", path.display())
    };
    ensure!(!models.is_empty(), "未配置模型");
    let mut ids = std::collections::HashSet::new();
    for m in &models {
        for id in [&m.id, &m.key] {
            ensure!(
                !id.trim().is_empty() && ids.insert(id.clone()),
                "模型 ID 或编号重复或无效"
            );
        }
    }
    Ok(models)
}
pub fn configure(models: &mut Vec<Model>, s: &Serve) -> Result<usize> {
    ensure!(
        (0.1..=3.0).contains(&s.budget_scale)
            && s.tree_temp.is_finite()
            && (0.1..=5.).contains(&s.tree_temp)
            && (0.01..=1.0).contains(&s.decay),
        "无效的树验证参数"
    );
    if let Some(path) = &s.model_dir {
        *models = vec![Model {
            key: "local".into(),
            id: s.model.clone(),
            label: s.model.clone(),
            model: path.canonicalize()?,
            vision: s.mmproj.clone(),
            draft: s.draft_model.clone(),
        }];
    }
    let i = models
        .iter()
        .position(|m| m.matches(&s.model))
        .context("找不到指定模型，请用 splash list 查看")?;
    if let Some(path) = &s.mmproj {
        models[i].vision = Some(path.clone());
    }
    if let Some(path) = &s.draft_model {
        models[i].draft = Some(path.clone());
    }
    if s.language_only {
        for m in models.iter_mut() {
            m.vision = None;
        }
    }
    if let Some(path) = &s.lora {
        check_gguf(path)?;
        ensure!(
            models.len() == 1,
            "使用 LoRA 时请通过 --model-dir 单独指定基础模型"
        );
    }
    models[i].verify()?;
    Ok(i)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn capacities() {
        assert_eq!(context("512K").unwrap(), DEFAULT_CTX);
        assert!(context("999999999K").is_err());
        assert!(context("0").is_err());
        assert_eq!(budget("44G").unwrap(), 44u64 << 30);
    }
    #[test]
    fn timeout() {
        assert_eq!(duration("10m").unwrap().as_secs(), 600);
        assert!(duration("-2").is_err());
        assert_eq!(duration("off").unwrap(), Duration::ZERO);
    }
    #[test]
    fn windows_prefill_selection() {
        let Some(Action::Serve(mut s)) = Cli::parse_from(["splash", "serve"]).command else {
            unreachable!()
        };
        let models: Vec<Model> =
            serde_json::from_str(include_str!("../config/models.example.json")).unwrap();
        assert_eq!(models[0].prefill_chunk(&s, Some(47_000)), 16_384);
        assert_eq!(models[0].prefill_chunk(&s, Some(44_500)), 8_192);
        assert_eq!(models[4].prefill_chunk(&s, Some(47_000)), 8_192);
        assert_eq!(models[0].prefill_chunk(&s, None), 0);
        s.prefill_chunk = 2048;
        assert_eq!(models[0].prefill_chunk(&s, Some(47_000)), 2048);
    }
    #[test]
    fn optional_vocab_budget() {
        let Some(Action::Serve(mut s)) = Cli::parse_from(["splash", "serve"]).command else {
            unreachable!()
        };
        let models: Vec<Model> =
            serde_json::from_str(include_str!("../config/models.example.json")).unwrap();
        let m = &models[0];
        assert!(m.vocab_screen(&s, Some(47_000)));
        assert!(!m.vocab_screen(&s, Some(42_700)));
        assert!(!m.vocab_screen(&s, None));
        s.full_vocab = true;
        assert!(!m.vocab_screen(&s, Some(47_000)));
        s.full_vocab = false;
        s.max_memory = Some(44u64 << 30);
        assert!(!m.vocab_screen(&s, Some(47_000)));
    }
    #[test]
    fn inventory() {
        let m: Vec<Model> = serde_json::from_str(include_str!("../config/models.example.json")).unwrap();
        assert_eq!(
            m.iter().map(|m| m.key.as_str()).collect::<String>(),
            "126789"
        );
        assert!(m.iter().all(|m| m.vision.is_some() && m.draft.is_some()));
    }
}
