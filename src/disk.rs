use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs::{self, File},
    io::{Read, Write},
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub fn fault(_name: &str) {
    #[cfg(feature = "faults")]
    if std::env::var("STRATUM_FAULT").as_deref() == Ok(_name) {
        if let Ok(path) = std::env::var("STRATUM_PAUSE") {
            fs::write(&path, b"ready").unwrap();
            while Path::new(&path).exists() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        } else {
            std::process::exit(77)
        }
    }
}
pub fn sync(f: &File) -> Result<()> {
    if unsafe { libc::fsync(f.as_raw_fd()) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}
pub fn digest(b: &[u8]) -> String {
    blake3::hash(b).to_hex().to_string()
}
pub fn read_checked(path: &Path, h: &str, len: u64) -> Result<Vec<u8>> {
    let mut d = Vec::new();
    read_into(path, h, len, &mut d)?;
    Ok(d)
}
pub fn read_into(path: &Path, h: &str, len: u64, d: &mut Vec<u8>) -> Result<()> {
    ensure!(read_available(path, h, len, d)?, "bad chunk {h}");
    Ok(())
}

// Missing or invalid bytes are erasures. Fail closed on other I/O errors.
pub fn read_available(path: &Path, h: &str, len: u64, d: &mut Vec<u8>) -> Result<bool> {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    d.resize(len as usize, 0);
    if let Err(e) = f.read_exact(d) {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            return Ok(false);
        }
        return Err(e.into());
    }
    Ok(f.read(&mut [0])? == 0 && digest(d) == h)
}
pub fn object(root: &Path, h: &str) -> Result<PathBuf> {
    ensure!(
        h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid digest"
    );
    Ok(root.join(h))
}
pub fn load<T: DeserializeOwned>(path: &Path) -> Result<T> {
    load_bound(path, None)
}
pub fn load_bound<T: DeserializeOwned>(path: &Path, expected: Option<&String>) -> Result<T> {
    let d = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        d.len() >= 64 && digest(&d[64..]).as_bytes() == &d[..64],
        "metadata checksum"
    );
    if let Some(root) = expected {
        ensure!(
            root.as_bytes() == &d[..64],
            "manifest digest mismatch for {}",
            path.display()
        );
    }
    Ok(serde_json::from_slice(&d[64..])?)
}
pub fn save(root: &Path, name: &str, value: &impl Serialize) -> Result<String> {
    let data = serde_json::to_vec(value)?;
    let hash = digest(&data);
    let mut buf = hash.as_bytes().to_vec();
    buf.extend(data);
    publish(root, name, &buf, name == "catalog")?;
    sync(&File::open(root)?)?;
    Ok(hash)
}
// Catalog updates and verified repairs use rename. A hard link elects one producer
// even when two processes stage the same rank or identical content.
pub fn publish(root: &Path, name: &str, data: &[u8], replace: bool) -> Result<()> {
    let dest = root.join(name);
    let (tmp, mut f) = temporary(root)?;
    let mid = data.len() / 2;
    f.write_all(&data[..mid])?;
    if name.len() == 64 {
        fault("partial_chunk")
    }
    f.write_all(&data[mid..])?;
    sync(&f)?;
    if replace {
        fault(if name == "catalog" {
            "before_catalog"
        } else {
            "before_repair"
        });
        fs::rename(tmp, dest)?;
        fault(if name == "catalog" {
            "after_catalog"
        } else {
            "after_repair"
        });
    } else {
        let linked = fs::hard_link(&tmp, &dest);
        fs::remove_file(tmp)?;
        if let Err(e) = linked {
            if e.kind() != std::io::ErrorKind::AlreadyExists || name.len() != 64 {
                return Err(e.into());
            }
            read_checked(&dest, name, data.len() as u64)?;
        }
    }
    Ok(())
}

pub fn temporary(root: &Path) -> Result<(PathBuf, File)> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    loop {
        let p = root.join(format!(
            ".tmp-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        match File::create_new(&p) {
            Ok(f) => return Ok((p, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
}
