// SPDX-License-Identifier: Apache-2.0
//! The training forward replaces selected liquid effective radii with constants from the base trajectory.
//! Its Jacobian is the unmodified TEMPO Jacobian followed by this diagonal zero/one projection.
use crate::{cuda::Cuda, dev, plan::{Operation, Plan}};
use serde_json::Value;
use std::{collections::HashMap, fs, path::Path};

struct RadiusMask {
    nz: usize,
    columns: usize,
    spans: Vec<(usize, usize)>,
}

pub(crate) struct OnsetTape {
    masks: HashMap<usize, RadiusMask>,
}

fn spans(words: &[u8]) -> Result<Vec<(usize,usize)>, String> {
    if words.iter().any(|v| *v > 1) { return Err("cloud-onset mask has a nonbinary byte".into()); }
    let mut spans = Vec::new();
    let mut at = 0;
    while at < words.len() {
        if words[at] == 0 { at += 1; continue; }
        let start = at;
        while at < words.len() && words[at] == 1 { at += 1; }
        spans.push((start, at-start));
    }
    Ok(spans)
}

impl OnsetTape {
    pub(crate) fn read(path: &Path, plan: &Plan) -> Result<Self,String> {
        let bytes = fs::read(path).map_err(|e| format!("cloud-onset tape {}: {e}",path.display()))?;
        let doc:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
        if doc["schema"] != "hex.training-decisions/v1" || doc["hold_new_cloud_radius"] != true {
            return Err("the specified forecast tape did not hold the cloud-onset radius".into());
        }
        let rows=doc["new_cloud_radius"].as_array().ok_or("cloud-onset records missing")?;
        // The supported single-rank forecast has one physical TEMPO column launch per physics step.
        // Map the physical ordinal to the real one-based plan step, including steps with no TEMPO call.
        let mut steps=Vec::new();
        for (i,frame) in plan.cadence.iter().enumerate() {
            let calls = frame.iter().filter_map(|b|plan.blocks.get(b)).flatten()
                .filter(|op| matches!(op,Operation::Kernel {function,..} if function == "tempo_warp_steps")).count();
            if calls > 1 { return Err(format!("cloud-onset step {} has {calls} TEMPO launches; spatial batching is ambiguous",i+1)); }
            if calls == 1 { steps.push(i+1); }
        }
        let mut masks=HashMap::new();
        for row in rows {
            let call=row["call"].as_u64().ok_or("cloud-onset row lacks a call")? as usize;
            let step=*steps.get(call).ok_or("cloud-onset call lies outside recorded plan")?;
            let nz=row["shape"][0].as_u64().ok_or("cloud-onset nz missing")? as usize;
            let columns=row["shape"][1].as_u64().ok_or("cloud-onset columns missing")? as usize;
            let file=format!("new-cloud-radius-{call:04}.mask.u8");
            if row["mask"] != file {return Err("cloud-onset mask filename does not identify the call".into());}
            let data=fs::read(path.with_file_name(file)).map_err(|e|e.to_string())?;
            if nz.checked_mul(columns) != Some(data.len()) || row["mask_sha256"] != crate::digest(&data) {
                return Err(format!("cloud-onset step {step}: corrupt mask or wrong shape"));
            }
            let runs=spans(&data)?;
            if row["selected"].as_u64()!=Some(runs.iter().map(|(_,n)| *n as u64).sum()) {
                return Err(format!("cloud-onset step {step}: selected count differs"));
            }
            if masks.insert(step,RadiusMask{nz,columns,spans:runs}).is_some() {
                return Err(format!("duplicate cloud-onset step {step}"));
            }
        }
        Ok(Self{masks})
    }

    pub(crate) unsafe fn project(&self,cuda:&Cuda,step:usize,nz:usize,columns:usize,vector:u64) -> Result<(),String> {
        let m=self.masks.get(&step).ok_or_else(||format!("cloud-onset radius mask missing for radiative step {step}"))?;
        if (m.nz,m.columns)!=(nz,columns) {return Err(format!("cloud-onset step {step}: native output shape differs"));}
        // TEMPO output layout is 14 3D fields, 10 surface fields, then p[0..3].
        let re_cloud = vector + 8*((15*nz+10)*columns) as u64;
        for &(start,len) in &m.spans {dev::zero(cuda,re_cloud+8*start as u64,8*len)?;}
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn selected_radius_spans_preserve_unselected_words() {
        assert_eq!(spans(&[0,1,1,0,0,1,0,1,1]).unwrap(),vec![(1,2),(5,1),(7,2)]);
        assert!(spans(&[0,2]).is_err());
    }
}
