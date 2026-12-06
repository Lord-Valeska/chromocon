We prepared the following tab-delimited data files associated with the paper “Genome-scale imaging of the 3D organization and transcriptional activity of chromatin” published in Cell (https://doi.org/10.1016/j.cell.2020.07.032): 

1.	chromosome21.tsv - containing the 3D positions of the genomic loci across chromosome 21 measured using the sequential hybridization approach, separated for each imaged chromosomal copy. In separate columns, we also indicate the genes measured within each locus, their transcriptional states and the 3D positions of the corresponding 5kb chromatin segments around their transcription starts sites.

2.	chromosome21-cell_cycle.tsv - a replicate containing the 3D positions of the genomic loci across chromosome 21 measured using the sequential hybridization approach, separated for each imaged chromosomal copy. In separate columns, we also indicate the genes measured within each locus, their transcriptional states and the 3D positions of the corresponding 5kb chromatin segment around the transcription starts sites. In this replicate, we also imaged cell-cycle markers and indicated the cell cycle phases of the cells in a separate column.

3.	chromosome2.tsv - containing the 3D positions of the genomic loci across chromosome 2 measured using the sequential hybridization approach, separated for each imaged chromosomal copy. 

4.	genomic-scale.tsv - containing the 3D positions of the genomic loci measured in the genome-scale measurements using the DNA-MERFISH approach, separated for each homologous copy of each chromosome in each single cell. In a separate column, we indicate the distances from the imaged loci to the nuclear lamina. 
3 replicate experiments are included in this file.

5.	genomic-scale-with transcription and nuclear bodies.tsv - containing the 3D positions of the genomic loci measured in the genome-scale measurements using the DNA-MERFISH approach, separated for each homologous copy of each chromosome in each single cell. In separate columns, we indicate for each locus whether the genes measured within it are actively transcribing and the distances from the locus to the nuclear lamina, the nearest nuclear speckle and the nearest nucleolus.
2 replicate experiments are included in this file.

6.	genomic-scale-amanitin.tsv - containing the 3D positions of the genomic loci measured in the genome-scale measurements using the DNA-MERFISH approach, separated for each homologous copy of each chromosome in each single cell for cells treated with α-amanitin. In separate columns, we indicate for each locus its distances to the nuclear lamina, the nearest nuclear speckle and nearest nucleolus where available.
2 replicate experiments are included in this file. We only measured the nuclear speckles and nucleoli in the first experiment.



We also included a Chromosome 2 p-arm replicate data file as described below, which has not been included in the Chromosome 2 p-arm analyses shown in the paper:

chromosome2_p-arm_replicate.tsv - containing the 3D positions of the genomic loci across the p-arm of Chromosome 2 measured using the sequential hybridization approach, separated for each imaged chromosomal copy. 



In addition, we include the following binned Hi-C contact matrices:

1. Hi-C_contacts_chromosome21.tsv: Hi-C contact matrix for Chromosome 21

2. Hi-C_contacts_chromosome2.tsv: Hi-C contact matrix for Chromosome 2

3. Hi-C_contacts_genome-scale.tsv: Genome-scale Hi-C contact matrix 

These Hi-C contact matrices, generated using Hi-C data published in Rao et al, Cell 2014, correspond to the genomic loci imaged in our work. To generate these Hi-C matrices, we created bins centered around the regions that we imaged and procured Hi-C data for these bins by summing the number of reads in higher resolution Hi-C data. The bin size used for the high-resolution Chr21 and Chr2 coordinates was 50 kb (same as the size of the targeted loci in imaging). The bin size used for the genomic-scale coordinates is 500 kb. We used a larger bin size in this case since the detected Hi-C contacts are relatively sparse for long-range interactions.



The genomic coordinates used in all data files are from the hg38 assembly.

The code used to generate the figures in our paper “Genome-scale imaging of the 3D organization and transcriptional activity of chromatin” (https://doi.org/10.1016/j.cell.2020.07.032) can be found at https://github.com/ZhuangLab/Chromatin_Analysis_2020_cell.    
