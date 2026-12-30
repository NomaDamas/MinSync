pub mod inverted;
pub mod native;
pub mod served;
pub mod tei;

use crate::error::Result;
use async_trait::async_trait;

pub use inl_sparse::{dot_terms, SparseVector, TopK};

#[async_trait]
pub trait SparseEncoder: Send + Sync {
    fn id(&self) -> &str;

    async fn encode(&self, texts: &[String]) -> Result<Vec<SparseVector>>;

    async fn encode_query(&self, text: &str) -> Result<SparseVector>;

    async fn count_truncated(&self, _texts: &[String]) -> Result<usize> {
        Ok(0)
    }

    fn max_length(&self) -> Option<usize> {
        None
    }

    fn is_deterministic(&self) -> bool {
        false
    }
}
