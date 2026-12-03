//! CLI wrapper for safet-inspector lib

use std::path::PathBuf;
use clap::Parser;
use safet_inspector;

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
#[group(required = true, multiple = false)]
struct Args {
    /// path/to/model/folder
    #[arg(short = 'p', long = "path", value_name = "MODEL")]
    path: Option<PathBuf>,

    /// path/to/single/.safetensors/file
    #[arg(short = 's', long = "single", value_name = "SAFETENSOR")]
    safet_file: Option<PathBuf>,

    /// path/to/model/.index.json
    #[arg(short = 'i', long = "index", value_name = "INDEX")]
    index_file: Option<PathBuf>,

    /// path/to/model/folder path/for/output
    #[arg(short = 'm', long = "merge", value_name = "MERGE")]
    pre_merge_path: Option<PathBuf>,
    post_merge_path: Option<PathBuf>
}

#[allow(unused)] // wip, sometimes printing reports etc
fn main() -> () {
    let args = Args::parse();

    if let Some(path) = args.path {
        match safet_inspector::safet_inspector(path) {
            Ok(report) => { }//println!("{:#?}", report) }
            Err(e) => {
                eprintln!("InspectorError: {}", e);
                std::process::exit(1);
           }
        }
    } else if let Some(safet_file) = args.safet_file {
        match safet_inspector::inspect_file(safet_file) {
            Ok(report) => { }//println!("{:#?}", report) }
            Err(e) => {
                eprintln!("InspectorError: {}", e);
                std::process::exit(1);
            }
        }
    } else if let Some(index_file) = args.index_file {
        match safet_inspector::inspect_sharded_model(index_file) {
            Ok(report) => { println!("{:#?}", report) }
            Err(e) => {
                eprintln!("InspectorError: {}", e);
                std::process::exit(1);
            }
        }
    } else if let Some(pre_merge_path) = args.pre_merge_path {
        if let Some(post_merge_path) = args.post_merge_path {
            match safet_inspector::unshard_model(pre_merge_path, post_merge_path) {
                Ok(report) => { println!("{:#?}", report) }
                Err(e) => {
                    eprintln!("InspectorError: {}", e);
                    std::process::exit(1);
                }
            }
        } else {    // default to output = input
            let post_merge_path = pre_merge_path.join("merged");
            match safet_inspector::unshard_model(pre_merge_path, post_merge_path) {
                Ok(report) => { println!("{:#?}", report) }
                Err(e) => {
                    eprintln!("InspectorError: {}", e);
                    std::process::exit(1);
                }
            }
        }
    }
}