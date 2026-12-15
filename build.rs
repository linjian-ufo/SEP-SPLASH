fn main() {
    println!("cargo:rerun-if-changed=native/splash.manifest");
    println!("cargo:rerun-if-changed=native/splash.rc");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile("native/splash.rc", embed_resource::NONE);
    }
}
