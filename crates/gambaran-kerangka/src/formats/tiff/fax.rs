//! CCITT fax compressions: modified Huffman (RLE / RLEW), Group 3, and Group 4.
//!
//! The 13-bit run lookup tables are initialized once globally via [`OnceLock`]
//! so each worker's [`FaxDecoder`] only carries two reusable row buffers.

use std::sync::OnceLock;

const RUN_BITS: u32 = 13;
const EOL_ZEROS: u32 = 11;

const WHITE_CODES: [(u8, u16); 91] = [
    (8, 0x35),
    (6, 0x07),
    (4, 0x07),
    (4, 0x08),
    (4, 0x0B),
    (4, 0x0C),
    (4, 0x0E),
    (4, 0x0F),
    (5, 0x13),
    (5, 0x14),
    (5, 0x07),
    (5, 0x08),
    (6, 0x08),
    (6, 0x03),
    (6, 0x34),
    (6, 0x35),
    (6, 0x2A),
    (6, 0x2B),
    (7, 0x27),
    (7, 0x0C),
    (7, 0x08),
    (7, 0x17),
    (7, 0x03),
    (7, 0x04),
    (7, 0x28),
    (7, 0x2B),
    (7, 0x13),
    (7, 0x24),
    (7, 0x18),
    (8, 0x02),
    (8, 0x03),
    (8, 0x1A),
    (8, 0x1B),
    (8, 0x12),
    (8, 0x13),
    (8, 0x14),
    (8, 0x15),
    (8, 0x16),
    (8, 0x17),
    (8, 0x28),
    (8, 0x29),
    (8, 0x2A),
    (8, 0x2B),
    (8, 0x2C),
    (8, 0x2D),
    (8, 0x04),
    (8, 0x05),
    (8, 0x0A),
    (8, 0x0B),
    (8, 0x52),
    (8, 0x53),
    (8, 0x54),
    (8, 0x55),
    (8, 0x24),
    (8, 0x25),
    (8, 0x58),
    (8, 0x59),
    (8, 0x5A),
    (8, 0x5B),
    (8, 0x4A),
    (8, 0x4B),
    (8, 0x32),
    (8, 0x33),
    (8, 0x34),
    (5, 0x1B),
    (5, 0x12),
    (6, 0x17),
    (7, 0x37),
    (8, 0x36),
    (8, 0x37),
    (8, 0x64),
    (8, 0x65),
    (8, 0x68),
    (8, 0x67),
    (9, 0xCC),
    (9, 0xCD),
    (9, 0xD2),
    (9, 0xD3),
    (9, 0xD4),
    (9, 0xD5),
    (9, 0xD6),
    (9, 0xD7),
    (9, 0xD8),
    (9, 0xD9),
    (9, 0xDA),
    (9, 0xDB),
    (9, 0x98),
    (9, 0x99),
    (9, 0x9A),
    (6, 0x18),
    (9, 0x9B),
];

const BLACK_CODES: [(u8, u16); 91] = [
    (10, 0x37),
    (3, 0x02),
    (2, 0x03),
    (2, 0x02),
    (3, 0x03),
    (4, 0x03),
    (4, 0x02),
    (5, 0x03),
    (6, 0x05),
    (6, 0x04),
    (7, 0x04),
    (7, 0x05),
    (7, 0x07),
    (8, 0x04),
    (8, 0x07),
    (9, 0x18),
    (10, 0x17),
    (10, 0x18),
    (10, 0x08),
    (11, 0x67),
    (11, 0x68),
    (11, 0x6C),
    (11, 0x37),
    (11, 0x28),
    (11, 0x17),
    (11, 0x18),
    (12, 0xCA),
    (12, 0xCB),
    (12, 0xCC),
    (12, 0xCD),
    (12, 0x68),
    (12, 0x69),
    (12, 0x6A),
    (12, 0x6B),
    (12, 0xD2),
    (12, 0xD3),
    (12, 0xD4),
    (12, 0xD5),
    (12, 0xD6),
    (12, 0xD7),
    (12, 0x6C),
    (12, 0x6D),
    (12, 0xDA),
    (12, 0xDB),
    (12, 0x54),
    (12, 0x55),
    (12, 0x56),
    (12, 0x57),
    (12, 0x64),
    (12, 0x65),
    (12, 0x52),
    (12, 0x53),
    (12, 0x24),
    (12, 0x37),
    (12, 0x38),
    (12, 0x27),
    (12, 0x28),
    (12, 0x58),
    (12, 0x59),
    (12, 0x2B),
    (12, 0x2C),
    (12, 0x5A),
    (12, 0x66),
    (12, 0x67),
    (10, 0x0F),
    (12, 0xC8),
    (12, 0xC9),
    (12, 0x5B),
    (12, 0x33),
    (12, 0x34),
    (12, 0x35),
    (13, 0x6C),
    (13, 0x6D),
    (13, 0x4A),
    (13, 0x4B),
    (13, 0x4C),
    (13, 0x4D),
    (13, 0x72),
    (13, 0x73),
    (13, 0x74),
    (13, 0x75),
    (13, 0x76),
    (13, 0x77),
    (13, 0x52),
    (13, 0x53),
    (13, 0x54),
    (13, 0x55),
    (13, 0x5A),
    (13, 0x5B),
    (13, 0x64),
    (13, 0x65),
];

const LONG_CODES: [(u8, u16); 13] = [
    (11, 0x08),
    (11, 0x0C),
    (11, 0x0D),
    (12, 0x12),
    (12, 0x13),
    (12, 0x14),
    (12, 0x15),
    (12, 0x16),
    (12, 0x17),
    (12, 0x1C),
    (12, 0x1D),
    (12, 0x1E),
    (12, 0x1F),
];

struct RunTables {
    white: Box<[u16; 1 << RUN_BITS]>,
    black: Box<[u16; 1 << RUN_BITS]>,
}

fn tables() -> &'static RunTables {
    static TABLES: OnceLock<RunTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let build = |codes: &[(u8, u16)]| {
            let mut table = vec![0u16; 1 << RUN_BITS];
            let runs = (0..64).chain((1..).map(|i| i * 64));
            let long_runs = (28..).map(|i| i * 64);
            for (&(length, code), run) in codes
                .iter()
                .zip(runs)
                .chain(LONG_CODES.iter().zip(long_runs))
            {
                let free = RUN_BITS - u32::from(length);
                let first = usize::from(code) << free;
                table[first..first + (1 << free)].fill((run << 4) | u16::from(length));
            }
            let boxed: Box<[u16]> = table.into_boxed_slice();
            boxed.try_into().expect("table length matches RUN_BITS")
        };
        RunTables {
            white: build(&WHITE_CODES),
            black: build(&BLACK_CODES),
        }
    })
}

/// Which fax variant a chunk uses.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum FaxKind {
    /// 1D modified Huffman with rows aligned to `bits` (8 for RLE, 16 for RLEW).
    Aligned(usize),
    /// Group 3 (T.4), optionally with 2D rows signalled after each EOL.
    Group3 { two_dimensional: bool },
    /// Group 4 (T.6), 2D rows with no EOL markers.
    Group4,
}

impl FaxKind {
    pub(super) fn from_tags(compression: u16, options: u32) -> Self {
        match compression {
            2 => Self::Aligned(8),
            32771 => Self::Aligned(16),
            3 => Self::Group3 {
                two_dimensional: options & 1 != 0,
            },
            _ => Self::Group4,
        }
    }
}

enum RowError {
    EndOfData,
    Corrupt,
}

struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl BitReader<'_> {
    #[inline(always)]
    fn peek(&self, count: u32) -> u32 {
        let byte = self.position >> 3;
        let word = if let Some(slice) = self.data.get(byte..byte + 4) {
            u32::from_be_bytes(slice.try_into().unwrap())
        } else {
            let mut buf = [0u8; 4];
            if let Some(rest) = self.data.get(byte..) {
                buf[..rest.len()].copy_from_slice(rest);
            }
            u32::from_be_bytes(buf)
        };
        (word << (self.position & 7)) >> (32 - count)
    }

    #[inline(always)]
    fn at_end(&self) -> bool {
        self.position >= self.data.len() * 8
    }

    fn skip_end_of_line(&mut self) -> bool {
        let start = self.position;
        let mut zeros = 0;
        while !self.at_end() {
            if self.peek(8) == 0 {
                zeros += 8;
                self.position += 8;
            } else if self.peek(1) == 0 {
                zeros += 1;
                self.position += 1;
            } else {
                break;
            }
        }
        if zeros >= EOL_ZEROS && !self.at_end() {
            self.position += 1;
            return true;
        }
        self.position = start;
        false
    }

    fn find_end_of_line(&mut self) -> bool {
        while !self.at_end() {
            if self.peek(EOL_ZEROS) == 0 {
                return true;
            }
            self.position += 1;
        }
        false
    }
}

/// Reusable CCITT fax decoder.
#[derive(Default)]
pub(super) struct FaxDecoder {
    above: Vec<u32>,
    current: Vec<u32>,
}

impl FaxDecoder {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Decodes `rows` rows of `width` pixels directly into one-byte-per-pixel
    /// output (`white` / `black` values). Returns the number of rows written.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_bytes(
        &mut self,
        kind: FaxKind,
        data: &[u8],
        width: usize,
        rows: usize,
        white: u8,
        black: u8,
        out: &mut [u8],
    ) -> usize {
        let tables = tables();
        let mut reader = BitReader { data, position: 0 };
        let mut written = 0;
        self.above.clear();

        for row in out.chunks_exact_mut(width).take(rows) {
            match self.decode_row(kind, tables, &mut reader, width as u32) {
                Ok(()) => {}
                Err(RowError::EndOfData) => break,
                Err(RowError::Corrupt) => {
                    if !matches!(kind, FaxKind::Group3 { .. }) || !reader.find_end_of_line() {
                        break;
                    }
                    row.fill(white);
                    written += 1;
                    continue;
                }
            }
            row.fill(white);
            for run in self.current.chunks(2) {
                let from = (run[0] as usize).min(width);
                let to = run.get(1).map_or(width, |&end| (end as usize).min(width));
                if from < to {
                    row[from..to].fill(black);
                }
            }
            written += 1;
            core::mem::swap(&mut self.above, &mut self.current);
        }
        written
    }

    /// Decodes `rows` rows of `width` pixels into packed 1-bit rows (black = 1).
    pub(super) fn decode_bits(
        &mut self,
        kind: FaxKind,
        data: &[u8],
        width: usize,
        rows: usize,
        out: &mut [u8],
    ) -> usize {
        let tables = tables();
        let row_bytes = width.div_ceil(8);
        let mut reader = BitReader { data, position: 0 };
        let mut written = 0;
        self.above.clear();

        for row in out.chunks_exact_mut(row_bytes).take(rows) {
            match self.decode_row(kind, tables, &mut reader, width as u32) {
                Ok(()) => {}
                Err(RowError::EndOfData) => break,
                Err(RowError::Corrupt) => {
                    if !matches!(kind, FaxKind::Group3 { .. }) || !reader.find_end_of_line() {
                        break;
                    }
                    row.fill(0);
                    written += 1;
                    continue;
                }
            }
            row.fill(0);
            for run in self.current.chunks(2) {
                let from = (run[0] as usize).min(width);
                let to = run.get(1).map_or(width, |&end| (end as usize).min(width));
                fill_black(row, from, to);
            }
            written += 1;
            core::mem::swap(&mut self.above, &mut self.current);
        }
        written
    }

    fn decode_row(
        &mut self,
        kind: FaxKind,
        tables: &RunTables,
        reader: &mut BitReader,
        width: u32,
    ) -> Result<(), RowError> {
        self.current.clear();
        match kind {
            FaxKind::Aligned(bits) => {
                reader.position = reader.position.next_multiple_of(bits);
                self.one_dimensional(tables, reader, width)
            }
            FaxKind::Group3 { two_dimensional } => {
                if reader.skip_end_of_line() {
                    let one = !two_dimensional || reader.peek(1) == 1;
                    reader.position += usize::from(two_dimensional);
                    if reader.peek(EOL_ZEROS) == 0 && reader.skip_end_of_line() {
                        return Err(RowError::EndOfData);
                    }
                    if !one {
                        return self.two_dimensional(tables, reader, width);
                    }
                }
                self.one_dimensional(tables, reader, width)
            }
            FaxKind::Group4 => self.two_dimensional(tables, reader, width),
        }
    }

    #[inline(always)]
    fn run(
        &self,
        tables: &RunTables,
        reader: &mut BitReader,
        color: usize,
    ) -> Result<u32, RowError> {
        let table = if color == 0 {
            &*tables.white
        } else {
            &*tables.black
        };
        let mut total = 0u32;
        loop {
            let entry = table[reader.peek(RUN_BITS) as usize];
            if entry == 0 {
                return Err(if reader.at_end() {
                    RowError::EndOfData
                } else {
                    RowError::Corrupt
                });
            }
            reader.position += usize::from(entry & 15);
            let run = u32::from(entry >> 4);
            total = total.saturating_add(run);
            if run < 64 {
                return Ok(total);
            }
        }
    }

    fn one_dimensional(
        &mut self,
        tables: &RunTables,
        reader: &mut BitReader,
        width: u32,
    ) -> Result<(), RowError> {
        let mut position = 0;
        let mut color = 0;
        while position < width {
            position = self
                .run(tables, reader, color)?
                .saturating_add(position)
                .min(width);
            self.current.push(position);
            color ^= 1;
        }
        Ok(())
    }

    fn two_dimensional(
        &mut self,
        tables: &RunTables,
        reader: &mut BitReader,
        width: u32,
    ) -> Result<(), RowError> {
        self.above.extend([width; 4]);
        let mut color = 0;
        let mut position = 0;
        let mut started = false;
        let mut above = 0;

        while position < width {
            while self.above[above] < width
                && (self.above[above] < position || (started && self.above[above] == position))
            {
                above += 2;
            }
            let bits = reader.peek(7);
            let (length, offset) = match bits {
                0b100_0000.. => (1, 3),
                0b011_0000.. => (3, 4),
                0b010_0000.. => (3, 2),
                0b001_0000.. => {
                    reader.position += 3;
                    for c in [color, color ^ 1] {
                        position = self
                            .run(tables, reader, c)?
                            .saturating_add(position)
                            .min(width);
                        self.current.push(position);
                    }
                    started = true;
                    continue;
                }
                0b000_1000.. => {
                    reader.position += 4;
                    position = self.above[above + 1];
                    started = true;
                    continue;
                }
                0b000_0110.. => (6, 5),
                0b000_0100.. => (6, 1),
                0b000_0011 => (7, 6),
                0b000_0010 => (7, 0),
                0b000_0001 => return Err(RowError::Corrupt),
                _ => return Err(RowError::EndOfData),
            };
            reader.position += length;
            let change = (self.above[above] + offset).saturating_sub(3).min(width);
            if change < position {
                return Err(RowError::Corrupt);
            }
            position = change;
            started = true;
            self.current.push(position);
            color ^= 1;
            above = if above > 0 { above - 1 } else { 1 };
        }
        Ok(())
    }
}

/// Sets bits `[start, end)` to 1 (MSB-first within each byte).
fn fill_black(row: &mut [u8], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let first_mask = 0xFFu8 >> (start & 7);
    let last_mask = !(0xFFu16 >> (end & 7)) as u8;
    let (first, last) = (start >> 3, end >> 3);
    if first == last {
        row[first] |= first_mask & last_mask;
        return;
    }
    row[first] |= first_mask;
    row[first + 1..last].fill(0xFF);
    if last_mask != 0 {
        row[last] |= last_mask;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_black_sets_exact_bit_range() {
        for start in 0..40 {
            for end in start..=40 {
                let mut row = [0u8; 5];
                fill_black(&mut row, start, end);
                for bit in 0..40 {
                    let set = row[bit / 8] & (0x80 >> (bit % 8)) != 0;
                    assert_eq!(set, (start..end).contains(&bit), "{start}..{end} bit {bit}");
                }
            }
        }
    }
}
