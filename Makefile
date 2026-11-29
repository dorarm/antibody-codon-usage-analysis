.DEFAULT_GOAL := main

UNPAIRED := unpaired-human unpaired-mouse unpaired-rat \
            unpaired-rhesus unpaired-camel unpaired-rabbit

PAIRED := paired-human paired-mouse paired-rat

LOG_DIR := logs

.PHONY: main-preprocess main-analysis main-figures main all $(UNPAIRED) $(PAIRED)

main-preprocess:
	ploomber build --partially 2.1-filter-antibody-data-units

main-analysis:
	ploomber build --partially build-paper-analyses

main-figures:
	ploomber build --entry-point pipeline.paper_figures.yaml --force

main:
	@set -eu; \
	export PLOOMBER_SEND_FINISH_EMAIL=False; \
	$(MAKE) main-preprocess; \
	$(MAKE) main-analysis; \
	$(MAKE) main-figures; \
	echo "Main builds completed."; \
	python -c 'from src import notifier; notifier.send_notification("main_builds_completed")'

all:
	@set -eu; \
	export PLOOMBER_SEND_FINISH_EMAIL=False; \
	mkdir -p $(LOG_DIR); \
	log_dir=$$(mktemp -d "$(LOG_DIR)/$$(date +%Y-%m-%d_%H-%M-%S)_XXXXXX"); \
	echo "Execution logs: $$log_dir"; \
	ploomber build --partially 2.0-compute-antibody-codon-counts-for-each-data-unit --env--data_type unpaired; \
	$(MAKE) $(UNPAIRED) LOG_DIR="$$log_dir"; \
	ploomber build --partially 2.0-compute-antibody-codon-counts-for-each-data-unit --env--data_type paired; \
	$(MAKE) $(PAIRED) LOG_DIR="$$log_dir"; \
	echo "All builds completed."; \
	python -c 'from src import notifier; notifier.send_notification("all_builds_completed")'

$(UNPAIRED) $(PAIRED):
	@set -eu; \
	mkdir -p $(LOG_DIR); \
	data_type=$(word 1,$(subst -, ,$@)); \
	species=$(word 2,$(subst -, ,$@)); \
	chains="heavy light"; \
	if [ "$$species" = "camel" ] || [ "$$species" = "rabbit" ]; then \
		chains="heavy"; \
	fi; \
	for chain in $$chains; do \
		label="$$data_type-$$chain-$$species"; \
		log="$(LOG_DIR)/$$label.log"; \
		echo "Starting $$label (log: $$log)"; \
		if ( \
			ploomber build --partially 2.1-filter-antibody-data-units \
				--env--data_type $$data_type --env--chain $$chain --env--species $$species && \
			ploomber build --partially build-paper-analyses \
				--env--data_type $$data_type --env--chain $$chain --env--species $$species && \
			ploomber build --entry-point pipeline.paper_figures.yaml --force \
				--env--data_type $$data_type --env--chain $$chain --env--species $$species \
		) > "$$log" 2>&1; then \
			echo "Completed $$label (log: $$log)"; \
		else \
			status=$$?; \
			echo "Failed $$label (log: $$log)" >&2; \
			exit "$$status"; \
		fi; \
	done
