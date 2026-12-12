use anyhow::Result;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let root = args.next().unwrap_or_default();
    if matches!(root.as_str(), "" | "-h" | "--help") {
        println!(
            "stratum STORE status | select | gc-plan | gc
stratum STORE inspect | progress | verify | audit | repair EPOCH
stratum STORE replicate EPOCH DESTINATION
stratum STORE repair-from EPOCH PEER

audit reports damaged objects. verify exits nonzero on damage.
repair-from uses a peer with the same pinned manifest digest.
repair replaces recoverable objects. gc removes unreachable files.
replicate writes an independent copy into an existing directory."
        );
        return Ok(());
    }
    let result = stratum::administer(root.into(), &args.collect::<Vec<_>>())?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
