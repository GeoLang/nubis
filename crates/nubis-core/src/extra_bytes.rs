use las::{Header, Vlr};

use crate::Error;
use crate::io::{EXTRA_BYTES_RECORD_ID, is_extra_bytes_record};

// LAS 1.4 has these places and type numbers in a description of extra bytes
const DESCRIPTION_BYTES: usize = 192;
const TYPE_BYTE: usize = 2;
const OPTIONS_BYTE: usize = 3;
const NAME: std::ops::Range<usize> = 4..36;
const UNUSED: std::ops::Range<usize> = 36..40;
const LOWEST_AND_HIGHEST: std::ops::Range<usize> = 64..112;
const TEXT_START: usize = 160;
const HAS_LOWEST_AND_HIGHEST: u8 = 0b0000_0110;
const TYPE_BYTES: [usize; 10] = [1, 1, 2, 2, 4, 4, 8, 8, 4, 8];

#[derive(Debug, Clone)]
struct ExtraAttribute {
    description: [u8; DESCRIPTION_BYTES],
    start: usize,
    length: usize,
}

impl ExtraAttribute {
    fn name(&self) -> String {
        String::from_utf8_lossy(&self.description[NAME])
            .trim_end_matches('\0')
            .to_string()
    }

    fn stores_the_same_as(&self, other: &Self) -> bool {
        self.description[..TEXT_START] == other.description[..TEXT_START]
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ExtraBytes {
    attributes: Vec<ExtraAttribute>,
    pub(crate) length: u16,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CopiedBytes {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) length: usize,
}

fn attribute_bytes(description: &[u8; DESCRIPTION_BYTES]) -> Result<usize, Error> {
    let number = usize::from(description[TYPE_BYTE]);
    match number {
        // LAS has the length in place of the options for the type 0
        0 => Ok(usize::from(description[OPTIONS_BYTE])),
        // LAS 1.4 had pairs and triples of the ten types until revision 14
        1..=30 => Ok(TYPE_BYTES[(number - 1) % 10] * ((number - 1) / 10 + 1)),
        _ => Err(Error::InvalidParameter(format!(
            "an extra attribute has the type {number}, which LAS does not have"
        ))),
    }
}

impl ExtraBytes {
    pub(crate) fn of(header: &Header) -> Result<Self, Error> {
        let mut attributes = Vec::new();
        let mut start = 0;
        for record in header
            .all_vlrs()
            .filter(|record| is_extra_bytes_record(record))
        {
            for description in record.data.as_chunks::<DESCRIPTION_BYTES>().0 {
                let length = attribute_bytes(description)?;
                let mut description = *description;
                if description[TYPE_BYTE] != 0 {
                    description[OPTIONS_BYTE] &= !HAS_LOWEST_AND_HIGHEST;
                }
                description[LOWEST_AND_HIGHEST].fill(0);
                description[UNUSED].fill(0);
                attributes.push(ExtraAttribute {
                    description,
                    start,
                    length,
                });
                start += length;
            }
        }
        Ok(Self {
            attributes,
            length: header.point_format().extra_bytes,
        })
    }

    fn described_bytes(&self) -> usize {
        self.attributes
            .iter()
            .map(|attribute| attribute.length)
            .sum()
    }

    fn has_the_layout_of(&self, other: &Self) -> bool {
        self.length == other.length
            && self.attributes.len() == other.attributes.len()
            && self
                .attributes
                .iter()
                .zip(&other.attributes)
                .all(|(one, other)| one.stores_the_same_as(other))
    }

    pub(crate) fn copies_into(&self, joined: &Self) -> Vec<CopiedBytes> {
        if self.has_the_layout_of(joined) {
            return vec![CopiedBytes {
                from: 0,
                to: 0,
                length: usize::from(self.length),
            }];
        }
        self.attributes
            .iter()
            .filter_map(|attribute| {
                let place = joined
                    .attributes
                    .iter()
                    .find(|joined| joined.stores_the_same_as(attribute))?;
                Some(CopiedBytes {
                    from: attribute.start,
                    to: place.start,
                    length: attribute.length,
                })
            })
            .collect()
    }
}

pub(crate) fn join_extra_bytes(scans_by_name: &[(&str, ExtraBytes)]) -> Result<ExtraBytes, Error> {
    let refused = |reason: String| Err(Error::InvalidParameter(reason));
    let (_, first) = &scans_by_name[0];
    if scans_by_name
        .iter()
        .all(|(_, other)| other.has_the_layout_of(first))
    {
        return Ok(first.clone());
    }
    if let Some((file_name, _)) = scans_by_name
        .iter()
        .find(|(_, scan)| scan.described_bytes() != usize::from(scan.length))
    {
        return refused(format!(
            "the points of {file_name} have extra bytes that the file does not describe, so they cannot be in one file with other scans"
        ));
    }
    let mut names = std::collections::HashSet::new();
    for (file_name, scan) in scans_by_name {
        names.clear();
        for attribute in &scan.attributes {
            if !names.insert(attribute.name()) {
                return refused(format!(
                    "{file_name} has two extra attributes with the name {}, so its points cannot be in one file with other scans",
                    attribute.name()
                ));
            }
        }
    }
    let mut attributes: Vec<ExtraAttribute> = Vec::new();
    let mut length = 0;
    let attributes_by_file = scans_by_name.iter().flat_map(|(file_name, scan)| {
        scan.attributes
            .iter()
            .map(move |attribute| (file_name, attribute))
    });
    for (file_name, attribute) in attributes_by_file {
        let same_name = attributes
            .iter()
            .find(|known| known.description[NAME] == attribute.description[NAME]);
        match same_name {
            Some(known) if known.stores_the_same_as(attribute) => {}
            Some(_) => {
                return refused(format!(
                    "the extra attribute {} has another type or scale in {file_name} than in a scan before it, so their points cannot be in one file",
                    attribute.name()
                ));
            }
            None => {
                attributes.push(ExtraAttribute {
                    start: length,
                    ..attribute.clone()
                });
                length += attribute.length;
            }
        }
    }
    let Ok(length) = u16::try_from(length) else {
        return refused("the scans have too many extra attributes for one file".to_string());
    };
    Ok(ExtraBytes { attributes, length })
}

pub(crate) fn extra_bytes_record(extra_bytes: &ExtraBytes) -> Option<Vlr> {
    let descriptions = extra_bytes
        .attributes
        .iter()
        .flat_map(|attribute| attribute.description);
    (!extra_bytes.attributes.is_empty()).then(|| Vlr {
        user_id: "LASF_Spec".to_string(),
        record_id: EXTRA_BYTES_RECORD_ID,
        description: "Extra bytes".to_string(),
        data: descriptions.collect(),
    })
}
