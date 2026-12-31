import json
from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src_app'))
from citylearn_project_scenarios import scenario_schema, TEMP_COLUMNS, SCENARIOS


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.schema=self.root/'schema.json'
        self.schema.write_text(json.dumps({'root_directory':None,'buildings':{'B1':{'weather':'weather.csv'}}}))
        self.weather=self.root/'weather.csv'
        pd.DataFrame({**{c:[25.,31.] for c in TEMP_COLUMNS},'solar':[0.,500.]}).to_csv(self.weather,index=False)
        (self.root/'extra.txt').write_text('unchanged')

    def test_nominal(self):
        with scenario_schema(self.schema,'nominal') as p:
            self.assertEqual(p,self.schema)

    def test_shift_and_cleanup(self):
        original=self.weather.read_bytes(); schema=self.schema.read_bytes()
        for name in ('warm','hot'):
            with scenario_schema(self.schema,name) as p:
                self.assertNotEqual(p,self.schema)
                df=pd.read_csv(p.parent/'weather.csv')
                for col in TEMP_COLUMNS:
                    np.testing.assert_allclose(df[col],[25+SCENARIOS[name],31+SCENARIOS[name]])
                self.assertEqual(df.solar.tolist(),[0.,500.])
                self.assertEqual(json.loads(p.read_text())['root_directory'],str(p.parent))
                self.assertEqual((p.parent/'extra.txt').read_text(),'unchanged')
            self.assertFalse(p.exists())
        self.assertEqual(self.weather.read_bytes(),original)
        self.assertEqual(self.schema.read_bytes(),schema)

    def test_unknown_scenario(self):
        with self.assertRaises(ValueError):
            with scenario_schema(self.schema,'bad'): pass

    def test_missing_column(self):
        df=pd.read_csv(self.weather).drop(columns=[TEMP_COLUMNS[0]])
        df.to_csv(self.weather,index=False)
        with self.assertRaises(KeyError):
            with scenario_schema(self.schema,'hot'): pass

if __name__=='__main__': unittest.main()
