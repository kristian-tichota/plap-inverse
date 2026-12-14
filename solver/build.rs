use std::{env, path::PathBuf};

fn main() {
    let root = PathBuf::from(env::var_os("DEP_SUNDIALS_ROOT").expect("sundials-sys must build its bundled libraries"));
    println!("cargo:rerun-if-changed=src/thomas.c");
    cc::Build::new().include(root.join("include")).file("src/thomas.c").compile("plap_thomas");
}
