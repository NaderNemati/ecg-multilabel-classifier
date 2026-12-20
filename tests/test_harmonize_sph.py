import unittest
import pandas as pd
from cbms2027.harmonize_sph import TARGETS, construct_map, harmonize

class HarmonizeSPH(unittest.TestCase):
    def test_explicit_correction_and_unknowns(self):
        aha=pd.DataFrame({"Code":["1","82","50","346","147","367"],
                          "Description":["Normal ECG","Prolonged PR interval","Atrial fibrillation","Rapid VR","T-wave abnormality","Inversion"]})
        snomed=pd.DataFrame({"SNOMEDCTCode":TARGETS})
        cross=pd.DataFrame({"AHA_Code":["82","50","50+346","147+367"],
                            "SNOMEDCTCode":["270492004","164889003","164889003","59931005"]})
        mapping,known=construct_map(cross,aha,snomed)
        df=pd.DataFrame({"dataset":["sph"]*4,"label_system":["AHA"]*4,
                         "record_id":["a","b","c","d"],"raw_labels":["1","82","50+346","147"]})
        matrix,report=harmonize(df,mapping,known,"normal-only")
        self.assertEqual(matrix["164947007"].tolist(),[0,1,-1,-1])
        self.assertTrue((matrix["270492004"]==-1).all())
        self.assertTrue((matrix["426783006"]==-1).all())
        self.assertEqual(matrix["164889003"].tolist(),[0,-1,1,-1])
        self.assertEqual(report["unmapped_aha_code_counts"],{"147":1})
        strict,_=harmonize(df,mapping,known,"positive-only")
        self.assertEqual(strict["164947007"].tolist(),[-1,1,-1,-1])
        self.assertFalse(report["publication_ready"])

if __name__=="__main__":
    unittest.main()
