//! First-run setup and connecting a model. With no config the daemon
//! writes the starter config ([`model::STARTER`], no model) and starts: a
//! model is optional. The running daemon's client host serves the optional
//! chat step and posts the first conversation's greeting once a model is
//! connected ([`channel`]), and connects a model where a conversation needs
//! one ([`model`], applied live). `aidaemon setup` connects one in this
//! terminal instead ([`text`]).

pub(crate) mod channel;
pub(crate) mod model;
pub(crate) mod progress;
pub(crate) mod text;
