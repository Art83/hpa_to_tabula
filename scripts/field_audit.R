# ===========================================================================
# concordR field audit: CSF and plasma protein interrogation
# ===========================================================================
# triage() returns independent gate columns and no verdict. Each gate is scored
# on its own footprint. The accept/caution/decline call is built here, in script.
# ===========================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(concordR)
})

OUT_DIR <- "audit_output"
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

BRAIN <- c("Caudate", "Cerebellum", "Cerebral cortex", "Hippocampus","Hypothalamus")
DETECTED_TS <- c("detected", "detected_1platform", "discordant")  # tissue = present


context_ok <- c("Cerebral cortex", "Hippocampus", "Caudate", "Cerebellum")

audit_call <- function(df) {
  plaus_ok <- df$biofluid_plausibility == "plausible" | df$biofluid_rescue %in% TRUE
  
  
  no_support <- df$concordance == "not_in_atlas" &
    df$tissue == "not_in_panel" &
    df$specificity == "na"
  
  wrong_tissue <- df$tissue != "systemic_na" &
    df$specificity == "specific" &
    df$primary_tissue != "multiple" &
    !is.na(df$primary_tissue) &
    !(df$primary_tissue %in% context_ok)
  
  decline  <- df$tissue == "mismatch" |
              (df$biofluid_plausibility == "implausible" & !(df$biofluid_rescue %in% TRUE)) |
              df$concordance == "suppressed" | wrong_tissue | no_support
  
  accept <- !decline &
    df$concordance == "concordant" &
    plaus_ok &
    df$specificity == "specific" &
    ( df$tissue == "systemic_na" |
        (df$tissue == "detected" & df$primary_tissue %in% context_ok) )
  factor(ifelse(decline, "decline", ifelse(accept, "accept", "caution")),
         levels = c("accept", "caution", "decline"))
}

# ===========================================================================
# Load
# ===========================================================================
proteins_df <- read.csv("proteins_for_study.csv",
                        stringsAsFactors = FALSE, strip.white = TRUE)
stopifnot("protein" %in% names(proteins_df), "tissue" %in% names(proteins_df))
proteins_df$tissue <- tolower(trimws(proteins_df$tissue))
stopifnot(all(proteins_df$tissue %in% c("csf", "plasma")))

csf_genes <- unique(proteins_df$protein[proteins_df$tissue == "csf"])
plasma_genes <- unique(proteins_df$protein[proteins_df$tissue == "plasma"])
cat(sprintf("Input: %d pairs (%d CSF, %d plasma)\n",
            nrow(proteins_df), length(csf_genes), length(plasma_genes)))

# ===========================================================================
# 1. Triage per fluid
# ===========================================================================
# CSF against cortex (a covered, two-platform brain region). Plasma systemic,
# so no tissue gate fires and the tissue column reads systemic_na.
audit_csf <- triage(csf_genes, sample_type = "csf",
                    context_tissue = "Cerebral cortex")
audit_csf$sample_type <- "csf"

audit_plasma <- triage(plasma_genes, sample_type = "plasma",context_tissue = "Cerebral cortex")
audit_plasma$sample_type <- "plasma"

audit_all <- rbind(audit_csf, audit_plasma)
audit_all$call <- audit_call(audit_all)
audit_all$in_atlas <- audit_all$concordance != "not_in_atlas"


# ===========================================================================
# 2. Per-gate shares, each gate independent
# ===========================================================================
cat("\n--- tissue ---\n"); print(table(audit_all$tissue, audit_all$sample_type))
cat("\n--- biofluid_plausibility ---\n"); print(table(audit_all$biofluid_plausibility, audit_all$sample_type))
cat("\n--- specificity ---\n"); print(table(audit_all$specificity, audit_all$sample_type))
cat("\n--- concordance ---\n"); print(table(audit_all$concordance, audit_all$sample_type))
cat("\n--- audit call ---\n"); print(table(audit_all$call, audit_all$sample_type))

# ===========================================================================
# 3. widest gate first, then narrow into the atlas
# ===========================================================================
cat("\n=== tissue, then concordance within mismatches ===\n")
cat("\n[all] by tissue:\n")
print(count(audit_all, tissue))

cat("\n[tissue == mismatch] by concordance:\n")
print(audit_all %>% filter(tissue == "mismatch") %>% count(concordance))

cat("\n[tissue == mismatch, in atlas] by concordance:\n")
print(audit_all %>% filter(tissue == "mismatch", concordance != "not_in_atlas") %>%
        count(concordance))

cat("\n[biofluid_plausibility == implausible] by tissue and concordance:\n")
print(audit_all %>% filter(biofluid_plausibility == "implausible") %>%
        count(tissue, concordance))

# ===========================================================================
# 4. Brain-region detection (CSF only)
# ===========================================================================
brain_tissue <- vapply(BRAIN, function(t)
  triage(csf_genes, sample_type = "csf", context_tissue = t)$tissue,
  character(length(csf_genes)))
rownames(brain_tissue) <- csf_genes

detected_region <- matrix(brain_tissue %in% DETECTED_TS, nrow = nrow(brain_tissue))
detected_any <- apply(detected_region, 1, any)
assessable <- apply(brain_tissue, 1, function(x) any(x != "not_in_panel"))

brain_df <- data.frame(gene_symbol = csf_genes,
                       detected_any_brain = detected_any,
                       assessable_in_brain = assessable,
                       brain_tissue, stringsAsFactors = FALSE, row.names = NULL)

n_assess <- sum(assessable)
n_neg <- sum(!detected_any & assessable)
cat(sprintf("\nCSF assessable in brain: %d; not detected in any region: %d (%.1f%%)\n",
            n_assess, n_neg, 100 * n_neg / n_assess))

# Per-region concordance class, from tissue_atlas where it lives.
ta <- concordR:::.ensure_tissue_atlas()
region_class <- do.call(rbind, lapply(BRAIN, function(t) {
  sub <- ta[ta$ts_tissue == t & toupper(ta$gene_symbol) %in% toupper(csf_genes), ]
  data.frame(region = t, n_in_atlas = nrow(sub),
             concordant = sum(sub$tissue_class == "concordant_in_tissue", na.rm = TRUE),
             suppressed = sum(sub$tissue_class == "suppressed_in_tissue", na.rm = TRUE),
             variable = sum(sub$tissue_class == "variable_in_tissue",   na.rm = TRUE),
             low_expr = sum(sub$tissue_class == "low_expression",       na.rm = TRUE),
             stringsAsFactors = FALSE)
}))
cat("\n--- CSF genes by per-region concordance class ---\n"); print(region_class)

# ===========================================================================
# 5. Translational pin: do the strongest brain DE hits survive the audit?
# ===========================================================================
load(file.path("D:/AZ/validation_study/results",
               "ms_diverse_frontal_processed.RData"))
de_rosmap <- ms_diverse_frontal$de

daps <- de_rosmap$gene[de_rosmap$adj.P.Val < 0.05]
nominated <- unique(audit_all$gene_symbol)
overlap <- intersect(daps, nominated)
cat(sprintf("\nBrain DAPs (adj.P < 0.05): %d / %d; also nominated: %d\n",
            length(daps), nrow(de_rosmap), length(overlap)))

ov <- audit_all[audit_all$gene_symbol %in% overlap, ]
ov <- ov[!duplicated(ov$gene_symbol), ]
cat("\n--- Audit call of nominated brain DAPs ---\n"); print(table(ov$call))
cat(sprintf("Not cleanly accepted: %d (%.1f%%)\n",
            sum(ov$call != "accept"), 100 * mean(ov$call != "accept")))

# most significant nominated DAPs, with every gate visible.
de_ov <- merge(ov[, c("gene_symbol", "call", "concordance", "biofluid_plausibility",
                      "tissue", "specificity", "primary_tissue")],
               de_rosmap[, c("gene", "adj.P.Val", "logFC")],
               by.x = "gene_symbol", by.y = "gene")
de_ov <- de_ov[order(de_ov$adj.P.Val), ]
cat("\n--- Top 15 most-significant nominated brain DAPs and their gates ---\n")
print(head(de_ov, 15))

# ===========================================================================
# 6. Figure and tables
# ===========================================================================
fig_df <- as.data.frame(table(call = audit_all$call, fluid = audit_all$sample_type))
fig <- ggplot(fig_df, aes(fluid, Freq, fill = call)) +
  geom_col(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c(accept = "#2c7", caution = "#fb3", decline = "#e54")) +
  labs(x = NULL, y = "share of nominations", title = "concordR audit call by fluid") +
  theme_minimal(base_size = 12)
ggsave(file.path(OUT_DIR, "figure1_audit_call.pdf"), fig, width = 7, height = 4)

write.csv(audit_all, file.path(OUT_DIR, "audit_full.csv"),            row.names = FALSE)
write.csv(brain_df, file.path(OUT_DIR, "audit_brain_detection.csv"), row.names = FALSE)
write.csv(region_class, file.path(OUT_DIR, "brain_region_class.csv"),    row.names = FALSE)
write.csv(de_ov, file.path(OUT_DIR, "nominated_brain_daps.csv"),  row.names = FALSE)

# ===========================================================================
# 7. Numbers for the last bit in paper
# ===========================================================================

# Config and helpers
# Subset to rows passing the first `upto` criteria. upto = 0 -> full dataset.
at_stage <- function(data, upto = length(crit_names)) {
  if (upto == 0) return(data)
  dplyr::filter(data, if_all(all_of(crit_names[seq_len(upto)])))
}

# Count any variable at any stage.
breakdown <- function(data, var, upto = 0) {
  at_stage(data, upto) %>%
    dplyr::count({{ var }}, name = "n") %>%
    dplyr::mutate(prop = n / sum(n))
}

TISSUE_OK <- c("coverage_limited", "detected", "detected_1platform", "discordant") # generous approach: even if the finding is inconsistent it counts
criteria <- rlang::exprs(
  detected = tissue %in% TISSUE_OK,
  plausible = biofluid_plausibility == "plausible",
  in_context = primary_tissue %in% BRAIN,
  concordant = concordance == "concordant"
)

crit_names <- names(criteria)

audit_flagged <- audit_all %>%
  filter(sample_type == "csf") %>% 
  mutate(!!!criteria) %>%
  mutate(across(all_of(crit_names), ~ tidyr::replace_na(.x, FALSE)))


# Not gated approach (paper numbers)
audit_flagged %>%
  summarise(across(all_of(crit_names), sum)) %>%
  tidyr::pivot_longer(everything(), names_to = "criterion", values_to = "n")


# Gated
funnel <- tibble(
  step = c("all", crit_names),
  n = c(nrow(audit_flagged),
           purrr::map_dbl(seq_along(crit_names), ~ nrow(at_stage(audit_flagged, .x))))
) %>%
  mutate(
    step  = forcats::fct_inorder(step),
    prop = n / first(n),
    lost = lag(n) - n,
    retention = n / lag(n)
  )


