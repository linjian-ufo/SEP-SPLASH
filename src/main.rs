mod audio;
mod budget;
mod config;
mod cuda;
mod gpu;
mod protocol;
mod scheduler;
mod server;
mod video;
use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use config::{Action, Cli, Model, Serve};
use scheduler::Fleet;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    io::{BufRead, BufReader, Write},
    net::{Ipv4Addr, TcpStream},
    process::Command,
    time::Duration,
};
#[cfg(windows)]
use windows_sys::Win32::{
    System::Console::{SetConsoleCP, SetConsoleOutputCP},
    UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL},
};
#[cfg(not(windows))]
fn browser(port: u16) {
    // A Linux host can be headless. Always print the URL even without a browser.
    if std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some() {
        std::thread::spawn(move || {
            let _ = Command::new("xdg-open")
                .arg(format!("http://127.0.0.1:{port}/"))
                .status();
        });
    }
}
#[cfg(windows)]
fn browser(port: u16) {
    let url: Vec<u16> = format!("http://127.0.0.1:{port}/\0")
        .encode_utf16()
        .collect();
    unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            std::ptr::null(),
            url.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        );
    }
}
fn stop(port: u16) -> Result<()> {
    let connect = || -> Result<TcpStream> {
        let c = TcpStream::connect_timeout(
            &(Ipv4Addr::LOCALHOST, port).into(),
            Duration::from_secs(2),
        )?;
        c.set_read_timeout(Some(Duration::from_secs(3)))?;
        Ok(c)
    };
    let mut c = connect()?;
    write!(
        c,
        "GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    )?;
    let headers = BufReader::new(c)
        .lines()
        .map_while(Result::ok)
        .take_while(|x| !x.is_empty())
        .collect::<Vec<_>>();
    let cookie = headers
        .iter()
        .find_map(|l| {
            l.strip_prefix("set-cookie: ada89_")
                .and_then(|x| x.split(';').next())
        })
        .context("No local SEP-SPLASH session found. No service was stopped. If the web UI is disabled, press Ctrl+C in the server console.")?;
    ensure!(
        cookie.len() == 65 && cookie.chars().all(|c| c.is_ascii_hexdigit() || c == '='),
        "Invalid session"
    );
    let mut c = connect()?;
    write!(
        c,
        "POST /admin/stop HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nCookie: ada89_{cookie}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )?;
    let mut status = String::new();
    BufReader::new(c).read_line(&mut status)?;
    ensure!(
        status.contains(" 200 "),
        "Unable to stop the server. A request may be in progress. {}",
        status.trim()
    );
    println!("Asked SEP-SPLASH to unload the model and exit.");
    Ok(())
}
async fn serve(mut models: Vec<Model>, s: Serve) -> Result<()> {
    let i = config::configure(&mut models, &s)?;
    let port = s.port;
    let key = match &s.api_key_file {
        Some(path) => config::secret(path)?,
        None => config::secret(&config::key_path()?)?,
    };
    let listener = tokio::net::TcpListener::bind((s.host, port))
        .await
        .with_context(|| {
            format!(
                "Cannot bind to {}:{port}. Existing services are still running. Select another port with --port.",
                s.host
            )
        })?;
    let open = !s.no_browser && !s.no_webui;
    println!(
        "SEP-SPLASH · {}:{port} · API key authentication enabled · Ctrl+C to exit",
        s.host
    );
    let (fleet, worker) = Fleet::start(s, models, i)?;
    let router = server::App::router(fleet.clone(), &key);
    drop(key);
    let mut stop = fleet.stop.subscribe();
    let owner = fleet.clone();
    tokio::spawn(async move {
        loop {
            let phase = owner.state.lock().unwrap().phase;
            if phase == "ready" {
                println!("http://127.0.0.1:{port}/");
                if open {
                    browser(port);
                }
                return;
            }
            if phase == "failed" {
                return;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    });
    let shutdown = fleet.clone();
    let res=axum::serve(listener,router.into_make_service_with_connect_info::<std::net::SocketAddr>()).with_graceful_shutdown(async move{
        tokio::select!{_ =tokio::signal::ctrl_c()=>{shutdown.shutdown(true);},_=stop.wait_for(|v|*v)=>{}}
    }).await;
    fleet.shutdown(true);
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("The inference thread exited unexpectedly"))?;
    res?;
    Ok(())
}
#[tokio::main(worker_threads = 4)]
async fn main() -> Result<()> {
    #[cfg(windows)]
    unsafe {
        SetConsoleOutputCP(65001);
        SetConsoleCP(65001);
    }
    let cli = Cli::parse();
    if let Some(Action::Stop { port }) = cli.command {
        return stop(port);
    }
    let models = config::catalog(cli.config.as_deref())?;
    let settings = match cli.command.unwrap_or(Action::List) {
        Action::Serve(s) => s,
        Action::Doctor | Action::List => {
            let mut good = true;
            for m in &models {
                let state = match m.verify() {
                    Ok(()) => "OK".to_string(),
                    Err(e) => {
                        good = false;
                        format!("{e:#}")
                    }
                };
                println!("[{}] {}  {}  {}", m.key, m.label, m.id, state);
            }
            if std::env::args().any(|x| x == "doctor") {
                let mut cmd = Command::new("nvidia-smi");
                #[cfg(windows)]
                cmd.creation_flags(0x08000000);
                let out = cmd
                    .args([
                        "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap",
                        "--format=csv",
                    ])
                    .output()?;
                println!("{}", String::from_utf8_lossy(&out.stdout));
                ensure!(out.status.success(), "NVIDIA driver not detected");
                if let Some(mem) = gpu::memory() {
                    println!(
                        "NVML · {} MiB free · {} MiB used · {} MiB reserved by the driver",
                        mem.free >> 20,
                        mem.used >> 20,
                        mem.reserved >> 20
                    );
                }
                let _lib = cuda::LibraryApi::load()?;
                let key = config::key_path()?;
                config::secret(&key)?;
                println!(
                    "CUDA library and Rust ABI match · Key file readable at {} · Default context {} tokens",
                    key.display(),
                    config::DEFAULT_CTX
                );
            }
            if !good {
                bail!("Some models or companion files are unavailable");
            }
            return Ok(());
        }
        Action::Stop { .. } => unreachable!(),
    };
    serve(models, *settings).await
}
