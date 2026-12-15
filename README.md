# README

The `archive-bam` command produces SAM/BAM/CRAM files usable both for archival
purposes and for running analyses, with the goal of eliminating the need to
store the original FASTQ files long-term.

This is accomplished by taking one or two alignment files and the FASTQ file(s)
used to produce those alignment files, and adding any trimmed parts of the
original FASTQ records to the alignment records as soft-clipped bases. When the
alignments contains additional or modified bases, e.g. due to masking or
merging, unmapped alignment records containing the original sequence/qualities
are add instead.

See below for limitations to this approach.

## Archiving an alignment file

The intended use is immediately after mapping, before any post-processing of the
alignments via tools such as `samtools calmd` or `samtools markdup` have taken
place: `trimming > mapping > archive-bam > post-processing > analyses`. If
post-processing has already been carried out, then it may have to be repeated
following archival.

**Archiving SE data**

```bash
adapterremoval3 --in-file1 reads_1.fq.gz [...]
bwa mem [...] | samtools view -Sb - > alignments.bam
archive-bam archive --fastq1 reads_1.fq.gz alignments.bam \
    --missing add --output archive.bam
```

**Archiving PE data**

```bash
adapterremoval3 --in-file1 reads_1.fq.gz [...]
bwa mem [...] | samtools view -Sb - > alignments.bam
archive-bam archive --fastq1 reads_1.fq.gz --fastq2 reads_2.fq.gz alignments.bam \
    --missing add --output archive.bam
```

This creates an archive named `archived.bam`, containing all original input
reads, including those discarded during the adapter trimming step (via
`--missing add`).

Additional BAM files, for example one containing merged reads, may be supplied
along with `alignments.bam`, provided that all BAM files are in the same order
as the FASTQ files.

## Converting archived alignments to FASTQ

There are two options for converting alignment files produced by `archive-bam`
to FASTQ files:

1. Using the `archive-bam dump` command, for producing a (near) exact copy of
   the original copy.
2. Using `samtools fastq` to produce a FASTQ file that retains the read names,
   bases, and and quality scores of the original FASTQ file.

Both of these methods are subject to the limitations described below.

The input file must have been generated using `archive-bam`, which can be
verified based on presence of a `@PG` tag in the alignment file header:

```bash
samtools view -H archive.bam | grep "^@PG.*PN:archive-bam"
@PG  ID:archive-bam  PN:archive-bam  PP:samtools  VN:0.1.0  [...]
```

Reads in the archived alignment file must be grouped by name before conversion,
which can be accomplished by using `samtools collate` or `samtools sort -n`. The
order does not need to match the original FASTQ files, unless recreating that
order is desired.

### Dumping FASTQ reads using `archive-bam dump`

Assuming that the sorting matches the original FASTQ files, the `archive-bam
dump` command will produce a near exact copy of the original FASTQ file:

```bash
archive-bam dump --alignment archive.bam --output-prefix reads
```

This writes paired reads to `reads_1.fq.gz` and `reads_2.fq.gz`, and single-end
reads to `reads.fq.gz`, preserving all properties of the original FASTQ file,
excepting those described in the 'Limitations' section. Depending on the content
of the BAM file, one ore more of these files may be empty.

### Dumping FASTQ reads using `samtools fastq`

Using `samtools fastq` produces a FASTQ file that retains the key properties of
the original FASTQ data, namely read-names, sequences, and qualities:

```bash
samtools view -u -e '!([Af] & 1)' archive.bam | samtools fastq -N - \
    -1 reads_1.fq.gz -2 reads_2.fq.gz -0 reads_other.fq.gz
```

However, this normalizes mate numbering to `/1` and `/2`, drops any
meta-information from the FASTQ headers, and does not include the validation
that `archive-bam dump` carries out during conversion.

## Archival format

### What is archived

- Mate number including separator character (e.g. `/1`, `.1`, etc.)
- Meta-data stored after the read name
- The unmodified sequence
- The unmodified qualities
- The number of reads in each FASTQ file and a checksum of these reads

### Checksumming

Archived BAM files include an unmapped, summary record without sequence and
qualities that records a order independent checksum of all archived information.
When dumping a BAM archive, this record is used to verify that the generated
output matches the original input. Archived BAMs may be merged, in which case
the checksums verify that all data across all merged files was dumped.

### What is NOT archived

- The identifier and optional meta-data following the `+` character on the third
  line of FASTQ records is neither recorded nor restored. It is assumed to be
  identical to the header line and therefore redundant, if present. It is
  furthermore not expected to be present in modern FASTQ data.

## Limitations

- The order of reads may not be preserved
- Input BAM and FASTQ files must be sorted using the same sorting algorithm. It
  is therefore recommended to perform archival directly after mapping, before
  any filtering and sorting has been performed.
- Multi-line FASTQ records are not supported.
- Only bases that can be represented in the SAM/BAM/CRAM formats can be
  archived: `archive` fails if the FASTQ files contain lowercase bases or
  non-IUPAC bases (such as '.'), which would be converted to uppercase and to
  'N', respectively.

### Currently not supported

- FASTA sequences
- Bases other than A, C, G, T, and N
- Updating tags that refer to the pre-archived sequences and qualities, such as
  `OS` and `OQ`.

## Known issues

- `bwa mem -p` may incorrectly flag paired reads as unpaired, causing
  `archive-bam` to fail with the message `multiple records named $QUERY`. Tested
  with bwa v0.7.17-r1188.
