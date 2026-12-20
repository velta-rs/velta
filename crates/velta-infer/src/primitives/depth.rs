/// Depth execution schedule controlling the order in which transformer layers run.
///
/// Supports standard sequential stacks as well as looped-depth transformers (Phase 3)
/// without altering model orchestration code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DepthSchedule {
    Standard {
        num_layers: usize,
    },
    Looped {
        prelude_layers: usize,
        loop_layers: usize,
        num_loops: usize,
        coda_layers: usize,
    },
}

impl DepthSchedule {
    pub fn standard(num_layers: usize) -> Self {
        Self::Standard { num_layers }
    }

    /// Return the flat ordered list of physical layer indices to execute for one forward pass.
    pub fn execution_order(&self) -> Vec<usize> {
        match *self {
            DepthSchedule::Standard { num_layers } => (0..num_layers).collect(),
            DepthSchedule::Looped {
                prelude_layers,
                loop_layers,
                num_loops,
                coda_layers,
            } => {
                let mut order =
                    Vec::with_capacity(prelude_layers + loop_layers * num_loops + coda_layers);
                for i in 0..prelude_layers {
                    order.push(i);
                }
                let loop_start = prelude_layers;
                for _ in 0..num_loops {
                    for i in 0..loop_layers {
                        order.push(loop_start + i);
                    }
                }
                let coda_start = prelude_layers + loop_layers;
                for i in 0..coda_layers {
                    order.push(coda_start + i);
                }
                order
            }
        }
    }
}
