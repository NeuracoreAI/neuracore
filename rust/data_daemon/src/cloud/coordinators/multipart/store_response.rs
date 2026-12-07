//! Fields read from the XML body of a store response.

use serde::Deserialize;

/// Error code GCS sends for an expired presigned URL.
const EXPIRED_TOKEN_CODE: &str = "ExpiredToken";
/// Error message S3 sends for an expired presigned URL.
const EXPIRED_REQUEST_MESSAGE: &str = "Request has expired";

/// The fields the daemon reads from an `<Error>` or a
/// `<CompleteMultipartUploadResult>` body.
#[derive(Debug, Default, Deserialize)]
pub(super) struct StoreResponse {
    #[serde(rename = "Code")]
    pub(super) code: Option<String>,
    #[serde(rename = "Message")]
    message: Option<String>,
    #[serde(rename = "ChecksumCRC32C")]
    pub(super) checksum_crc32c: Option<String>,
}

impl StoreResponse {
    /// A body that is not XML has none of the fields.
    pub(super) fn parse(body: &str) -> Self {
        quick_xml::de::from_str(body).unwrap_or_default()
    }

    pub(super) fn url_expired(&self) -> bool {
        self.code.as_deref() == Some(EXPIRED_TOKEN_CODE)
            || self.message.as_deref() == Some(EXPIRED_REQUEST_MESSAGE)
    }
}
