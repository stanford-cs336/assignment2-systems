import pandas as pd


table=pd.DataFrame(dict(size=['small','medium','large','xl','10B'],d_model=[768,1024,1280,2560,4608],d_ff=[3072,4096,5120,10240,12288],num_layers=[12,24,36,32,50],num_heads=[12,16,20,32,36]))
print(table.to_latex(index=False,formatters={"name": str.upper},float_format="{:.1f}".format))

table_mean_T4=pd.DataFrame(dict(gpu=['gpt2small 10wm n100','gpt2medium','gpt2large'],forward_time=[0.7659860899671912,9.624087293613702,0],forward_backward=[6.5380395757779475,0,0],training_time=[8.251199829056858,0,0]))
print(table_mean_T4.to_latex(index=False,formatters={"name": str.upper},float_format="{:.3f}".format))
table_var_T4=pd.DataFrame(dict(gpu=['gpt2small 10wm n100','gpt2medium','gpt2large'],forward_time=[0.23365450187381698,34.01936780661364,0],forward_backward=[450.6310267909053,0,0],training_time=[19.977462563296868,0,0]))
print(table_var_T4.to_latex(index=False,formatters={"name": str.upper},float_format="{:.3f}".format))

table_mean_T4_2_10=pd.DataFrame(dict(gpu=['gpt2small mean 2wm n10','var'],forward_time=[0.6551223693415522,0.07171003194109779],forward_backward=[1.9281472397968173,0.02105003660749241],training_time=[2.048426703736186,0.0017662565865842902]))
table_mean_T4_30_10=pd.DataFrame(dict(gpu=['gpt2small mean 30wm n10','var'],forward_time=[0.6683126049116254,0.08753254248989982],forward_backward=[1.975259299390018,0.08479771219794228],training_time=[2.084865375049412,0.005274025531188755]))
table_mean_T4_30_100=pd.DataFrame(dict(gpu=['gpt2small mean 30wm n100','var'],forward_time=[0.6946045792289078,0.14978391444408667],forward_backward=[5.00534600732848, 601.1171791885339],training_time=[8.27876150192693, 19.21827646826214]))
print(table_mean_T4_2_10.to_latex(index=False,formatters={"name": str.upper},float_format="{:.3f}".format))
print(table_mean_T4_30_10.to_latex(index=False,formatters={"name": str.upper},float_format="{:.3f}".format))
print(table_mean_T4_30_100.to_latex(index=False,formatters={"name": str.upper},float_format="{:.3f}".format))

#0w n100 gpt 
table_mean_A6000_0_100=pd.DataFrame(dict(gpu=['Mean small','Var Small','Mean Medium','Var medium'],forwardtime=[0.18961805718019606, 6.435969652471935,0.529797844029963, 0.0002966711503222079],forwardbackward=[0.5016479481570423, 0.19047899653971354,1.5142630081810058, 0.001744596540220087],trainingtime=[0.5375589442811907, 0.013646206064697637,1.6142584666237234, 0.001938893781817298]))

print(table_mean_A6000_0_100.to_latex(index=False,formatters={"name": str.upper},float_format="{:.4f}".format))

#10 w n100 
table_mean_A6000_10_100=pd.DataFrame(dict(gpu=['Mean small','Var Small','Mean medium','Var medium'],forwardtime=[0.16762068454176188, 0.043055820170534144,0.5308222327753902, 0.00016312508543351854],forwardbackward=[0.5016479481570423, 0.19047899653971354,1.5138789524510503, 0.001193838878240393],trainingtime=[0.5375589442811907, 0.013646206064697637,1.612476182859391, 0.0019283514792768051]))

print(table_mean_A6000_10_100.to_latex(index=False,formatters={"name": str.upper},float_format="{:.4f}".format))


table_gpu=pd.DataFrame(dict(operations=['Matmuls', 'elementwise','vectorize'],forwardpass=[0.56,0.105,0.229],forwardbackward=[0.58,0.13,0.18],training=[0.54,0.11,0.27]))
print(table_gpu.to_latex(index=False,formatters={"name": str.upper},float_format="{:.3f}".format))

table_gpu_attention=pd.DataFrame(dict(operations=['softmax','QueryKey','reshape','Value','Output'],time=[1.193,0.569,0.228,0.51,0.43],Flops=['$5BHT^{2}$','$2BHT^{2}d_{head}$','$BHT^{2}$', '$BHT^{2}d_{head}$','$BHT^{2}d_{head}$']))

print(table_gpu_attention.to_latex(index=False,formatters={"name": str.upper},float_format="{:.3f}".format))

table_error=pd.DataFrame(dict(operations=['FP32 end-to-end','FP16 end-to-end','FP32 -> FP16','FP32->FP16->FP32'],error=[10.0001, 9.9531, 10.0021, 10.0021]))
print(table_error.to_latex(index=False,formatters={"name": str.upper},float_format="{:.4f}".format) )
def write_latex(table):
    print
    return 

print(f'test')
