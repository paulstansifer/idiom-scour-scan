use clap::Parser;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token_type::LlamaTokenAttr;
use llm::tok_to_str;
use pool::LetterPool;
use search::{manual_search, SearchState};
use serde::{Deserialize, Serialize};
use std::io::{BufRead as _, Write as _};
use std::sync::atomic::AtomicBool;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

mod corpus;
mod cost_cal;
mod llm;
mod pool;
mod remaining_letters_neural_net;
mod search;

use corpus::Strip;
use cost_cal::{calibrate_costs, measure_costs, predict_strip, Stats};

fn init_tracing(args: &Args) {
    let format = tracing_subscriber::fmt::layer().compact();
    let level = if args.verbose > 0 {
        tracing_subscriber::filter::LevelFilter::INFO.into()
    } else {
        tracing_subscriber::filter::LevelFilter::ERROR.into()
    };
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or(tracing_subscriber::EnvFilter::default().add_directive(level));

    tracing_subscriber::registry()
        .with(format)
        .with(filter)
        .init();
}

#[derive(Parser, Debug, Clone, Serialize, Deserialize)]
pub struct Args {
    /// Path to the .gguf model file
    #[arg(short, long)]
    model: String,

    #[arg(short, long, action = clap::ArgAction::Count)]
    verbose: u8,

    /// Don't store the model on the GPU.
    #[arg(long, action = clap::ArgAction::SetTrue)]
    no_gpu: bool,

    /// Calculate costs and calibrate them against a search
    #[arg(long, action = clap::ArgAction::SetTrue)]
    calibrate_costs: bool,

    /// String to prepend to every strip.
    #[arg(short, long, default_value(""))]
    prompt_prefix: String,

    // Filename to load a prompt from
    #[arg(long)]
    prompt_file: Option<String>,

    #[arg(short, long, default_value("1"))]
    workers: u8,

    /// Just complete a prefix, using a sensible sampler
    #[arg(long)]
    complete: Option<String>,

    /// Score tokens for the given strip ID.
    #[arg(long)]
    tok_score: Option<usize>,

    /// For tok-score, use a different solution.
    /// For search-one, remove this from the letter pool, treating it as a known solution
    /// (I guess "suffix" is being used two different ways here; sorry!)
    #[arg(long)]
    suffix: Option<String>,

    /// Perform a search on the given strip ID, or loading a saved search
    #[arg(long)]
    search_one: Option<String>,

    /// Recover the HOF from a save file.
    #[arg(long)]
    recover_hof: Option<String>,

    /// Start the search from the prefixes in the given file, instead of the empty prefix.
    #[arg(long)]
    prefix_file: Option<String>,

    /// Ignore the given prefixes
    #[arg(long)]
    banned_prefix_file: Option<String>,

    /// Interactively manually examine completions for the given strip ID.
    #[arg(long)]
    search_manual: Option<usize>,

    /// Display the tokenization of the given string
    #[arg(long)]
    tokenize: Option<String>,

    /// Find a pangram for the given prefix
    #[arg(long)]
    pangram: Option<String>,

    /// Don't care about whether the theory of ties is respected
    #[arg(long, action = clap::ArgAction::SetTrue)]
    ignore_ties: bool,

    #[command(flatten)]
    score_params: crate::search::ScoreArgs,
}

fn complete(prefix: &str, max_new_toks: u32, model: &LlamaModel) {
    print!("{prefix}>>>");
    let prefix_tokens = model
        .str_to_token(prefix, llama_cpp_2::model::AddBos::Always)
        .unwrap();
    let n_toks = prefix_tokens.len() as u32 + max_new_toks;

    let params = llama_cpp_2::context::params::LlamaContextParams::default()
        .with_n_ctx(std::num::NonZero::new(n_toks));

    let mut ctx = {
        let _stderr_gag = gag::Gag::stderr().unwrap();
        model.new_context(&llm::BACKEND, params).unwrap()
    };

    let mut batch = LlamaBatch::new(n_toks as usize, 1);
    for (i, tok) in prefix_tokens.iter().enumerate() {
        batch
            .add(*tok, i as i32, &[0], i + 1 == prefix_tokens.len())
            .unwrap()
    }

    use llama_cpp_2::sampling::LlamaSampler;

    // This is suuuuuper ad-hoc.
    let mut sampler = LlamaSampler::chain(
        [
            // TODO: maybe add LLamaSampler::penalties(). I haven't tested this since I changed it for the new version.
            LlamaSampler::mirostat_v2(0, 0.1, 5.0),
        ],
        /*no_perf*/ true,
    );

    for i in 0..max_new_toks {
        ctx.decode(&mut batch).expect("failed to eval");
        let token = sampler.sample(&ctx, batch.n_tokens() - 1);

        sampler.accept(token);

        if token == model.token_eos() {
            eprintln!();
            break;
        }

        let output_str = tok_to_str(token, model);

        print!("{output_str}");
        std::io::Write::flush(&mut std::io::stdout()).unwrap();

        batch.clear();
        batch
            .add(token, prefix_tokens.len() as i32 + i as i32, &[0], true)
            .unwrap();
    }
}

static TIME_TO_QUIT: std::sync::atomic::AtomicBool = AtomicBool::new(false);

fn get_strip(id: usize, prompt: std::rc::Rc<String>) -> Strip {
    if id == 1663 {
        return Strip {
            leadup: String::from_utf8(std::fs::read("corpus/1663-prefix.txt").unwrap()).unwrap(),
            prompt: prompt,
            punchline: "ttttttttttttooooooooooeeeeeeeeaaaaaaallllllnnnnnnuuuuuuiiiiisssssdddddhhhhhyyyyyIIrrrfffbbwwkcmvg:,!!".to_owned(),
            id: 1663,
        };
    }
    let strips = corpus::get_strips("corpus/validation_strips.csv", prompt);
    for strip in strips {
        if strip.id == id {
            return strip;
        }
    }
    panic!("Strip with id {id} not found!");
}

fn main() {
    use signal_hook::{
        consts::{SIGINT, SIGTERM},
        iterator::Signals,
    };
    let args = Args::parse();
    init_tracing(&args); // TODO: no longer has any effect, I think.

    let mut signals = Signals::new(&[SIGTERM, SIGINT]).unwrap();

    std::thread::spawn(move || {
        for _ in signals.forever() {
            TIME_TO_QUIT.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    });

    let model = llm::model_from_gguf(&args.model, !args.no_gpu);

    // Can use "corpus/dictionary_filter.txt", but it's not worth it.
    let words = corpus::get_words("corpus/allowed_words.txt", None);

    let prompt = std::rc::Rc::new(match args.prompt_file {
        Some(ref file) => std::fs::read_to_string(file).unwrap(),
        None => args.prompt_prefix.clone(),
    });

    if args.calibrate_costs {
        let strips = corpus::get_strips("corpus/validation_strips.csv", prompt);

        calibrate_costs(&strips, &words, &model, &args);
    } else if let Some(ref pfx) = args.complete {
        if let Ok(id) = pfx.parse::<usize>() {
            complete(&get_strip(id, prompt).leadup, 200, &model);
        } else {
            complete(&pfx, 200, &model);
        }
    } else if let Some(id) = args.tok_score {
        let mut stats = Stats::default();
        let strip = get_strip(id, prompt);
        predict_strip(&strip, args.suffix.as_deref(), &model, &mut stats);
        println!("{}", stats.details);
    } else if let Some(ref search) = args.search_one {
        if let Ok(id) = search.parse::<usize>() {
            let mut hints = if id == 1663 {
                search::Hints::for_1663(&words, !args.ignore_ties, &model)
            } else {
                search::Hints::from_strip(&get_strip(id, prompt), &words, !args.ignore_ties, &model)
            };

            if let Some(ref suffix) = args.suffix {
                let mut suffix = suffix.clone();
                if !suffix.ends_with("!!") {
                    suffix += "!!";
                }
                if !suffix.ends_with("w!!") {
                    panic!("Suffix '{suffix}' doesn't end with 'w!!'");
                }
                suffix = suffix.replace(" ", "");
                assert!(!suffix.contains("fundamental"));
                // "!!" was never in the letter pool
                hints.letter_pool.remove_str(&suffix.replace("!", ""));
                hints.suffix = Some(suffix);

                hints.letter_pool.clear_last_letter();
            }

            let prefixes = if let Some(prefix_file) = args.prefix_file.as_ref() {
                std::fs::read_to_string(prefix_file)
                    .unwrap()
                    .split("\n")
                    .map(|s| s.to_owned())
                    .collect()
            } else {
                vec![]
            };

            let mut search = SearchState::new(&model, hints, None, prefixes, &args);
            search.search();
        } else {
            let mut search = SearchState::load(&search, &model);
            search.search();
        }
    } else if let Some(hof_file) = args.recover_hof {
        let search = SearchState::load(&hof_file, &model);
        search.hof_write();
    } else if let Some(id) = args.search_manual {
        let hints = if id == 1663 {
            search::Hints::for_1663(&words, !args.ignore_ties, &model)
        } else {
            search::Hints::from_strip(&get_strip(id, prompt), &words, !args.ignore_ties, &model)
        };
        //println!("{}", &hints.context.chars());  //TODOTODOTODO

        manual_search(&model, hints.clone(), "");

        print!("> ");
        std::io::stdout().flush().unwrap();
        let reader = std::io::BufReader::new(std::io::stdin());
        for line in reader.lines() {
            match line {
                Ok(line) => {
                    manual_search(&model, hints.clone(), &line);
                }
                Err(err) => {
                    panic!("{:?}", err);
                }
            }
            print!("> ");
            std::io::stdout().flush().unwrap();
        }
    } else if let Some(s) = args.tokenize {
        let toks = llm::str_to_tokens(&s, &model);
        let mut s_top = String::new();
        let mut s_bot = String::new();
        for tok in toks {
            let tok_str = tok_to_str(tok, &model).replace("\n", "\\n");
            s_top += &format!("'{}' ", tok_str);
            s_bot += &format!(" {}", tok.0);

            if model.token_attr(tok).contains(LlamaTokenAttr::Control) {
                s_bot += "[C]"
            }

            while s_bot.len() < s_top.len() {
                s_bot += " ";
            }
            while s_top.len() < s_bot.len() {
                s_top += " ";
            }
        }
        print!("{s_top}\n{s_bot}\n");
    } else if let Some(ref prefix) = args.pangram {
        let pangram_hints = search::Hints {
            context: prefix.clone(),
            id: 0,
            goal: None,
            goal_toks: None,
            letter_pool: LetterPool::just_letters_from_text(
                "abcdefghijklmnopqrstuvwxyz,,,,...!!??::;;''''\"\"\"\"&**//----",
            ),
            vocab: pool::no_vocab(),
            longest_word_len: None,
            longest_token: None,
            token_size: 1000,
            suffix: None,
        };
        let mut search = SearchState::new(&model, pangram_hints, None, vec![], &args);
        search.search();
    } else {
        // Strips withheld from the 3550 corpus. Pre-3550 models may perform better because of memorization.
        let strips = corpus::get_strips("corpus/validation_strips.csv", prompt);
        measure_costs(&strips, &model, &args);
    }
}

/*
       let candidates: &Vec<llama_token_data> = &candidates.lock().unwrap();

       println!("{} ...: ({} candidates)", punchline, candidates.len());

       let mut tok_s = "   ".to_string();
       let mut prb_s = "   ".to_string();
       let mut lgt_s = "   ".to_string();

       for candidate in candidates.iter().take(10) {
           let one_tok = vec![Token(candidate.id)];
           write!(tok_s, "{:>10}", ctx.model().decode_tokens(one_tok.iter())).unwrap();
           if candidate.p < 0.01 {
               write!(prb_s, "{:>9.2}%", candidate.p * 100.0).unwrap();
           } else if candidate.p < 0.1 {
               write!(prb_s, "{:>9.1}%", candidate.p * 100.0).unwrap();
           } else {
               write!(prb_s, "{:>9.0}%", candidate.p * 100.0).unwrap();
           }
           write!(lgt_s, "{:>10.1}", candidate.logit).unwrap();
       }
       print!("{}\n{}\n{}\n", tok_s, prb_s, lgt_s);
*/
