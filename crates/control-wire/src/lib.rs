//! Iroh control-plane transport between gateway and workers.

mod codec;
mod gateway;
mod session;
mod worker;

pub use aqd_stage_wire::IrohBind;
pub use codec::{decode_message, encode_message};
pub use gateway::{ControlDisconnectHandler, ControlHub, ControlMessageHandler};
pub use session::{ControlPlane, OnDialFailure};
pub use worker::ControlClient;

pub const CONTROL_ALPN: &[u8] = b"aqd/control/1";
