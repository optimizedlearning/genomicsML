import argparse

parser = argparse.ArgumentParser(description='Pretrain a BERT model on genomic data.')

parser.add_argument('--experiment_name',type=str)
parser.add_argument('--part',type=str)
args = parser.parse_args()


if   args.experiment_name == "GSM1660004":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660004/GSM1660004_chr"
    folder_postfix = ".bedgraph"
    
elif args.experiment_name == "GSM1660007":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660007/GSM1660007_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660010":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660010/GSM1660010_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660013":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660013/GSM1660013_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660016":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660016/GSM1660016_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660019":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660019/GSM1660019_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660022":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660022/GSM1660022_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660025":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660025/GSM1660025_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660052":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660052/GSM1660052_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660053":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660053/GSM1660053_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660054":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660054/GSM1660054_chr"
    folder_postfix = ".bedgraph"

elif args.experiment_name == "GSM1660055":
    folder_prefix = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/beds_by_experiment/GSM1660055/GSM1660055_chr"
    folder_postfix = ".bedgraph"

if args.part=="1_1":
    input_file = "list_tab_one_third_first.txt"
    output_postfix="_1_1.txt"
elif args.part=="1_2":
    input_file = "list_tab_one_third_second.txt"
    output_postfix="_1_2.txt"
elif args.part=="1_3":
    input_file = "list_tab_one_third_third.txt"
    output_postfix="_1_3.txt"
elif args.part=="2":
    input_file = "list_tab_2_third.txt"
    output_postfix="_2.txt"
elif args.part=="3":
    input_file = "list_tab_3_third.txt"
    output_postfix="_3.txt"


output_file_name = folder_prefix+output_postfix
output_file = open(output_file_name, "w")

num_lines=0
count=0
for line in open(input_file, 'r'):
    #print("count", count)
    count=count+1
    a = line.split()
    
    # OPEN reference file 
    chrm_num = a[5]
    chrm_file= folder_prefix+str(chrm_num)+folder_postfix
    ref_file = open(chrm_file, "r")
    
    # Initialize the target
    target_scores=""
    target_length=0
    
    current_line = ref_file.readline()
    ref= current_line.split()
    # Find each position 
    #print("int(a[4])+1-int(a[3])",int(a[4])+1-int(a[3]))
    
    for i in range(int(a[3]), int(a[4])+1):
        
        found = False
        end = False
        
        while (not found) or (not end) :
#             print("found", found )
#             print("end", end )
            
            if len(current_line) == 0:
                end = True
                print("already to end")
                break
            
            
#             print("int(ref[1])",int(ref[1]))
#             print("int(ref[2])",int(ref[2]))
#             print("i",i)
#             print("i>=int(ref[1])",i>=int(ref[1]))
#             print("i<=int(ref[2])",i<=int(ref[2]))
            if (i>=int(ref[1])) and (i<=int(ref[2])):
#                 print("found ", i)
                if target_scores=="":
                    target_scores= str(int(float(ref[3])))
                else: 
                    target_scores= target_scores+"#"+str(int(float(ref[3])))
                target_length=target_length+1
                found=True
                break
            else: 
                current_line = ref_file.readline()
                ref= current_line.split()
                
        if end and (not found):
            print("can't find",chrm_num," ",i)
            target_scores=target_scores+"#"+"0"
            target_length=target_length+1
            ref_file = open(chrm_file, "r")
            current_line = ref_file.readline()
            ref = current_line.split()
    if target_length==896:
        
        output_file.write(a[0]+"\t"+a[1]+"\t"+a[2]+"\t"+a[3]+"\t"+a[4]+"\t"+target_scores+"\n")
        num_lines= num_lines+1
        if num_lines%10==0:
            print("num_lines", num_lines)
    else:
        print("oh no ")
        
        print(target_length)
        print(target_scores)
            
    
print("num_lines", num_lines)    
    
    
    
    